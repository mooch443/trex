#include "VisualIdentification.h"
#include <core/SettingsPaths.h>
#include <ml/AccumulationRuntime.h>
#include <python/PythonWrapper.h>
#include <misc/Image.h>
#include <misc/Path.h>
#include <misc/frame_t.h>
#include <processing/Background.h>
#include <processing/PVBlob.h>
#include <tracking/Stuffs.h>
#include <tracking/LockGuard.h>
#include <tracking/Tracker.h>
#include <misc/cnpy_wrapper.h>
#include <file/DataLocation.h>
#include <tracking/IndividualManager.h>
#include <python/ModuleProxy.h>
#include <processing/encoding.h>

namespace Python {

namespace py = Python;

using namespace cmn;
using namespace track;
using namespace track::vi;

static constexpr auto module_name = "visual_recognition_torch";
static std::mutex image_size_mutex;
static std::weak_ptr<const Size2> held_image_size;

static std::shared_ptr<const Size2> active_image_size() {
    std::lock_guard guard(image_size_mutex);
    return held_image_size.lock();
}

static bool has_held_image_size() {
    std::lock_guard guard(image_size_mutex);
    return not held_image_size.expired();
}

static Size2 network_image_size(const VINetwork::Settings& settings) {
    if(auto size = active_image_size())
        return *size;
    return settings.image_size;
}

VINetwork::Settings VINetwork::settings() {
    return GlobalSettings::read([](const Configuration&) {
        return Settings{
            .image_size = READ_SETTING(individual_image_size, Size2),
            .normalization = default_config::valid_individual_image_normalization(),
            .image_scale = READ_SETTING(individual_image_scale, std::optional<double>),
            .model_version = READ_SETTING(visual_identification_version, default_config::visual_identification_version_t::Class),
            .midline_invert = BOOL_SETTING(midline_invert),
            .track_threshold = READ_SETTING(track_threshold, int)
        };
    });
}

glz::generic VINetwork::Settings::to_json() const {
    return glz::generic::object_t{
        {"individual_image_size", cvt2json(image_size)},
        {"individual_image_scale", cvt2json(image_scale)},
        {"individual_image_normalization", cvt2json(normalization)},
        {"midline_invert", midline_invert},
        {"track_threshold", track_threshold},
        {"visual_identification_version", cvt2json(model_version)}
    };
}

static glz::generic::object_t review_request(const file::Path& path) {
    auto fields = VINetwork::settings().to_json();
    return {{"path", path.str()}, {"current", std::move(fields)},
            {"channels", int(required_image_channels(Background::meta_encoding()))},
            {"num_classes", std::max(1u, FAST_SETTING(track_max_individuals))}};
}

std::string VINetwork::Average::toStr() const {
    return "<s:"+Meta::toStr(samples)+" v:"+Meta::toStr(values)+">";
}

std::shared_ptr<VINetwork> VINetwork::instance() {
    static std::mutex _instance_mutex;
    static std::shared_ptr<VINetwork> _instance;
    
    std::unique_lock guard(_instance_mutex);
    if(!_instance)
        _instance = std::shared_ptr<VINetwork>(new VINetwork);
    return _instance;
}

VINetwork::~VINetwork() {
    Print("Destroying VINetwork.");
}

VINetwork::VINetwork()
    : _network("VINetwork")
{
    _settings_callback = GlobalSettings::register_callbacks<sprite::RegisterInit::DONT_TRIGGER>({
        "individual_image_size", "individual_image_normalization", "individual_image_scale",
        "calculate_posture", "visual_identification_version", "midline_invert", "track_threshold"
    }, [this](std::string_view key) {
        invalidate_predictions();
        if(is_in(key, "individual_image_size", "visual_identification_version", "individual_image_scale"))
            settings_changed();
    });
    
    _network.setup = [this](){
        py::check_correct_thread_id();
        //py::schedule([this]() {
            setup(false);
        //}).get();
    };
    _network.unsetup = [](){
        Print("Unsetup.");
    };
}

bool VINetwork::is_good(const track::BasicStuff *basic,
                        const track::PostureStuff *posture)
{
    return track::can_use_visual_identification(basic, posture);
}

VINetwork::Status VINetwork::status(){
    auto ptr = instance();
    const bool processing = has_held_image_size() || accumulation_runtime::current();
    std::lock_guard guard(ptr->_data_mutex);
    auto status = ptr->_status;
    status.busy |= processing;
    return status;
}

file::Path VINetwork::network_path(std::string_view suffix, const Configuration* config) {
    if(not config) {
        return GlobalSettings::read([&](const Configuration& current) {
            return network_path(suffix, &current);
        });
    }

    const auto filename = cmn::settings::choose_output_name(*config).path().remove_extension();
    return file::DataLocation::parse("output", file::Path("vi") / (filename.str() + std::string(suffix)), config);
}

file::Path VINetwork::prepare_output_path() {
    auto path = network_path();
    const auto directory = path.remove_filename();
    if(not directory.is_folder()) {
        directory.create_folder();
        // Check the filesystem again after creating the directory.
        if(not file::Path(directory.str()).is_folder())
            throw SoftException("Cannot create VI output directory ", directory,
                                ". Check that the output location is writable and that no file has the same name.");
        Print("Created folder ", directory);
    }
    return path;
}

void VINetwork::invalidate_predictions() {
    std::lock_guard guard(_data_mutex);
    ++_status.revision;
}

void VINetwork::set_status(Status status) {
    auto ptr = instance();
    std::lock_guard guard(ptr->_data_mutex);
    status.revision = ptr->_status.revision + 1;
    ptr->_status = std::move(status);
}

void VINetwork::add_percent_callback(
     const char *identifier,
     std::function<void (float, const std::string &)> && fn)
{
    std::unique_lock guard(instance()->_data_mutex);
    if(instance()->_callbacks.count(identifier)) {
        FormatWarning("Identifier ", std::string(identifier), " already present in callbacks.");
    }
    
    instance()->_callbacks[identifier] = std::move(fn);
}

void VINetwork::setup(bool force) {
    prefixed_print("VINetwork", "Checking reload (",force,")...");
    auto result = py::check_module(module_name);
    if(result || force || py::is_none("classes", module_name)) {
        //prefixed_print("VINetwork", "Need to reload with variables: device = ", no_quotes(Meta::toStr(py::variable_to_string("device", module_name))), " classes = ", no_quotes(Meta::toStr(py::variable_to_string("classes", module_name))), " image_channels = ", no_quotes(Meta::toStr(py::variable_to_string("image_channels", module_name))), " output_path = ", no_quotes(Meta::toStr(py::variable_to_string("output_path", module_name))), " filename = ", no_quotes(Meta::toStr(py::variable_to_string("filename", module_name))), " model = ", no_quotes(utils::ShortenText(Meta::toStr(py::variable_to_string("model", module_name)), 25)));
        
        uint32_t N = FAST_SETTING(track_max_individuals) ? FAST_SETTING(track_max_individuals) : 1u;
        std::vector<uint32_t> ids;
        ids.resize(N);
        
        for(uint32_t i=0; i<N; ++i)
            ids[i] = i;
        
        uint64_t batch_size = ids.size(); // compute the next highest power of 2 of 32-bit v
        batch_size = max(batch_size, 64u);
        
        if(batch_size < 128)
            batch_size = next_pow2<uint64_t>(batch_size);
        else
            batch_size = 128;
        
        const auto current = settings();
        const auto version = current.model_version;
        Print("network version: ", version);
    
        py::set_variable("accumulation_step", (long_t)-1, module_name);
        py::set_variable("network_version", version.toStr(), module_name);
        py::set_variable("classes", ids, module_name);
        const auto size = network_image_size(current);
        py::set_variable("image_width", int(size.width), module_name);
        py::set_variable("image_height", int(size.height), module_name);
        py::set_variable("learning_rate", READ_SETTING(gpu_learning_rate, float), module_name);
        py::set_variable("batch_size", (long_t)batch_size, module_name);
        py::set_variable("video_length", narrow_cast<long_t>(READ_SETTING(video_length, uint64_t)), module_name);
        py::set_variable("verbosity", uint32_t(READ_SETTING(gpu_verbosity, default_config::gpu_verbosity_t::Class)));
        
        const auto filename = network_path();
        
        auto image_mode = Background::meta_encoding();
        py::set_variable("image_channels", (long_t)required_image_channels(image_mode), module_name);
        py::set_variable("output_path", filename.str(), module_name);
        py::set_variable("output_prefix", READ_SETTING(output_prefix, file::RelativePath).str(), module_name);
        py::set_variable("filename", READ_SETTING(filename, file::Filename).str(), module_name);
        
        if(!py::valid("model", module_name)) {
            FormatWarning("No model set in ", module_name,".");
            //py::run(module_name, "reinitialize_network");
        }

        //prefixed_print("VINetwork", "Done reloading with variables: device = ", no_quotes(Meta::toStr(py::variable_to_string("device", module_name))), " classes = ", no_quotes(Meta::toStr(py::variable_to_string("classes", module_name))), " image_channels = ", no_quotes(Meta::toStr(py::variable_to_string("image_channels", module_name))), " output_path = ", no_quotes(Meta::toStr(py::variable_to_string("output_path", module_name))), " filename = ", no_quotes(Meta::toStr(py::variable_to_string("filename", module_name))), " model = ", no_quotes(utils::ShortenText(Meta::toStr(py::variable_to_string("model", module_name)), 25)));
    }
        
    set_work_variables(result || force);
}

void VINetwork::set_abort_training(std::function<bool ()> abort_function) {
    instance()->abort_function = abort_function;
}
void VINetwork::set_skip_button(std::function<bool ()> skip_function) {
    instance()->skip_function = skip_function;
}

void VINetwork::set_work_variables(bool force) {
    if(force || py::is_none("update_work_percent", module_name))
    {
        //prefixed_print("VINetwork", "Need to reload with variables: \nupdate_work_percent = ", no_quotes(Meta::toStr(py::variable_to_string("update_work_percent", module_name))), "\nupdate_work_description = ", no_quotes(Meta::toStr(py::variable_to_string("update_work_description", module_name))), "\nset_stop_reason = ", no_quotes(Meta::toStr(py::variable_to_string("set_stop_reason", module_name))), "\nset_per_class_accuracy = ", no_quotes(Meta::toStr(py::variable_to_string("set_per_class_accuracy", module_name))), "\nset_uniqueness_history = ", no_quotes(Meta::toStr(py::variable_to_string("set_uniqueness_history", module_name))), "\nget_abort_training = ", no_quotes(Meta::toStr(py::variable_to_string("get_abort_training", module_name))), "\nget_skip_step = ", no_quotes(Meta::toStr(py::variable_to_string("get_skip_step", module_name))), "\nmodel = ", no_quotes(utils::ShortenText(Meta::toStr(py::variable_to_string("model", module_name)), 25)));
        
        py::set_function("get_abort_training", (std::function<bool()>)[this]() -> bool {
            return abort_function ? abort_function() : false;
        }, module_name);
        py::set_function("get_skip_step", (std::function<bool()>)[this]() -> bool {
            return skip_function ? skip_function() : false;
        }, module_name);
        
        py::set_function("estimate_uniqueness", (std::function<float(void)>)[](void) -> float {
            if (auto* session = accumulation_runtime::current())
                return session->estimate_uniqueness();
            FormatWarning("There is currently no accumulation in progress.");
            return 0;
            
        }, module_name);
        py::set_function("acceptable_uniqueness", (std::function<float(void)>)[](void) -> float {
            if(accumulation_runtime::current())
                return READ_SETTING(accumulation_sufficient_uniqueness, float);
            FormatWarning("There is currently no accumulation in progress.");
            return -1;
            
        }, module_name);
        py::set_function("accepted_uniqueness", (std::function<float(void)>)[](void) -> float {
            if (auto* session = accumulation_runtime::current())
                return session->accepted_uniqueness_threshold();
            FormatWarning("There is currently no accumulation in progress.");
            return -1;
            
        }, module_name);
        py::set_function("update_work_percent", [this](float x) {
            for(auto& [id, c] : _callbacks)
                c(x, "");
        }, module_name);
        py::set_function("update_work_description", [this](std::string x) {
            for(auto& [id, c] : _callbacks)
                c(-1, x);
            
        }, module_name);
        py::set_function("set_stop_reason", [](std::string x) {
            if (auto* session = accumulation_runtime::current()) {
                session->update_last_stop_reason(x);
            } else
                FormatWarning("No accumulation object set.");
        }, module_name);
        py::set_function("set_per_class_accuracy", [](std::vector<float> x) {
            if (auto* session = accumulation_runtime::current()) {
                session->update_per_class_accuracy(x);
            } else
                FormatWarning("No accumulation object set.");
        }, module_name);
        py::set_function("set_uniqueness_history", [](std::vector<float> x) {
            if (auto* session = accumulation_runtime::current()) {
                session->update_uniqueness_history(x);
            } else
                FormatWarning("No accumulation object set.");
        }, module_name);

        //prefixed_print("VINetwork", "Done reloading with variables: \nupdate_work_percent = ", no_quotes(Meta::toStr(py::variable_to_string("update_work_percent", module_name))), "\nupdate_work_description = ", no_quotes(Meta::toStr(py::variable_to_string("update_work_description", module_name))), "\nset_stop_reason = ", no_quotes(Meta::toStr(py::variable_to_string("set_stop_reason", module_name))), "\nset_per_class_accuracy = ", no_quotes(Meta::toStr(py::variable_to_string("set_per_class_accuracy", module_name))), "\nset_uniqueness_history = ", no_quotes(Meta::toStr(py::variable_to_string("set_uniqueness_history", module_name))), "\nget_abort_training = ", no_quotes(Meta::toStr(py::variable_to_string("get_abort_training", module_name))), "\nget_skip_step = ", no_quotes(Meta::toStr(py::variable_to_string("get_skip_step", module_name))), "\nmodel = ", no_quotes(utils::ShortenText(Meta::toStr(py::variable_to_string("model", module_name)), 25)));
    }
}

void VINetwork::unset_work_variables() {
    try {
        py::schedule([](){
            try {
                py::unset_function("update_work_percent", module_name);
                py::unset_function("update_work_description", module_name);
                py::unset_function("set_stop_reason", module_name);
                py::unset_function("set_per_class_accuracy", module_name);
                py::unset_function("set_uniqueness_history", module_name);
                py::unset_function("get_abort_training", module_name);
                py::unset_function("get_skip_step", module_name);
                py::unset_function("classes", module_name);
            } catch(...) {
                FormatExcept("Failed to unset some variables.");
            }
            
        }).get();
    } catch(const std::future_error& e) {
        throw SoftException("Failed to unsetup python (", std::string(e.what()),")");
    }
}

void VINetwork::reinitialize_internal() {
    py::check_correct_thread_id();
    setup(true);
    py::run(module_name, "reinitialize_network");
    
    VIWeights weights;
    weights._status = VIWeights::Status::NONE;
    weights._loaded = true;
    weights._path = {};
    weights._uniqueness.reset();
    set_status(Status{ .weights = std::make_shared<const VIWeights>(std::move(weights)) });
}

static bool weights_available_at(const file::Path& path) {
    // Selecting a dictionary also accepts its sibling inference graph.
    constexpr std::string_view suffix = "_dict.pth";
    if(path.str().ends_with(suffix)) {
        const auto base = path.str().substr(0, path.str().size() - suffix.size());
        return path.is_regular()
            || file::Path(base + "_model.pt2").is_regular()
            || file::Path(base + "_model.pth").is_regular();
    }
    if(path.str().ends_with(".pt2") || path.str().ends_with(".pt") || path.str().ends_with(".pth"))
        return path.is_regular();

    for(auto suffix : {"_dict.pth", ".pth", "_model.pt2", "_model.pth"}) {
        if(file::Path(path.str() + suffix).is_regular())
            return true;
    }
    return false;
}

file::Path VINetwork::default_weights_path(const Configuration* config) {
    const auto path = network_path("_weights", config);
    if(weights_available_at(path))
        return path;

    const auto legacy = file::DataLocation::parse("output", path.filename(), config);
    return weights_available_at(legacy) ? legacy : path;
}

static file::Path find_weights(file::Path requested = {}) {
    if(requested.empty())
        requested = READ_SETTING(visual_identification_model_path, std::optional<file::Path>).value_or(file::Path{});
    if(requested.empty())
        return VINetwork::default_weights_path();

    return GlobalSettings::read([&](const Configuration& config) {
        const auto input = file::DataLocation::parse("input", requested, &config);
        if(requested.is_absolute() || weights_available_at(input))
            return input;
        const auto output = file::DataLocation::parse("output", requested, &config);
        if(weights_available_at(output))
            return output;
        if(not requested.remove_filename().empty())
            return requested;
        const auto vi_output = file::DataLocation::parse("output", file::Path("vi") / requested, &config);
        return weights_available_at(vi_output) ? vi_output : requested;
    });
}

void VINetwork::load_weights_internal(const file::Path& path) {
    refresh_settings();
    try {
        const auto json = py::run(module_name, "load_weights", find_weights(path).str());
        const auto str = glz::prettify_json(glz::write_json(json).value());
        Print("\tReloaded weights: ", no_quotes(str));
        
        auto weights = VIWeights::fromStr(str);
        if(not weights._model_type.empty())
            SETTING(visual_identification_version) = default_config::visual_identification_version_t::get(weights._model_type);
        set_status(Status{.weights = std::make_shared<const VIWeights>(std::move(weights))});
    } catch(...) {
        set_status(Status{});
        throw;
    }
}

void VINetwork::refresh_settings() {
    const auto current = settings();
    const auto size = network_image_size(current);
    auto loaded = py::run(module_name, "refresh_settings", glz::generic::object_t{
        {"width", int(size.width)}, {"height", int(size.height)},
        {"model_version", current.model_version.toStr()}
    });
    if(loaded && not loaded->get_boolean()) {
        std::lock_guard guard(_data_mutex);
        if(_status.weights && _status.weights->loaded()) {
            _status.weights.reset();
            ++_status.revision;
        }
    }
}

std::shared_ptr<const Size2> VINetwork::hold_image_size() {
    struct HeldSize : Size2 {
        default_config::visual_identification_version_t::Class model_version;

        explicit HeldSize(const Settings& settings)
            : Size2(settings.image_size), model_version(settings.model_version) {}

        ~HeldSize() {
            try {
                const auto current = VINetwork::settings();
                if(*this != current.image_size || model_version != current.model_version)
                    VINetwork::settings_changed();
            } catch(const std::exception& e) {
                FormatExcept("Could not refresh VI settings: ", e.what());
            }
        }
    };

    const auto requested = settings();
    std::lock_guard guard(image_size_mutex);
    if(auto size = held_image_size.lock())
        return size;
    auto size = std::make_shared<HeldSize>(requested);
    held_image_size = size;
    return size;
}

void VINetwork::settings_changed() {
    if(not py::python_initialized() || has_held_image_size())
        return;

    (void)py::schedule(py::pack([](){
        if(not has_held_image_size() && py::has_loaded_module(module_name))
            instance()->refresh_settings();
    }), py::Flag::FORCE_ASYNC);
}

void VINetwork::load_weights(file::Path path) {
    py::schedule(PackagedTask{
        ._network = &_network,
        ._task = PromisedTask([this, path = std::move(path)]() { load_weights_internal(path); }),
        ._can_run_before_init = true
    }).get();
}


bool VINetwork::weights_available() {
    return weights_available_at(default_weights_path());
}

std::expected<VINetwork::WeightReview, std::string> VINetwork::get_available_weights(WeightLookup lookup)
{
    auto ptr = instance();
    if(not ptr)
        throw SoftException("No instance of a VINetwork could be fetched.");

    std::expected<WeightReview, std::string> weights;
    py::schedule(py::pack([&]() {
        auto current = status();
        if(not current.busy && current.has_weights()) {
            ptr->refresh_settings();
            current = status();
        }
        
        if(current.busy && lookup == WeightLookup::ReviewFromDisk) {
            weights = std::unexpected("VI is busy.");
            return;
        }
        
        if(current.busy || (current.has_weights() && lookup != WeightLookup::ReviewFromDisk)) {
            if(current.weights)
                weights->weights = *current.weights;
            return;
        }

        ptr->setup(not current.has_weights());
        
        const auto candidate = find_weights();
        const bool review = lookup != WeightLookup::Compatible;
        
        auto result =
            review
                ? py::run(module_name, "review_weights", review_request(candidate))
                : py::run(module_name, "find_available_weights", candidate.str());
        
        if(result && result->is_string()) {
            weights = std::unexpected(result->get_string());
            
        } else if(result && result->is_object()) {
            const auto json = glz::write_json(*result).value();
            if(review)
                weights = glz::read_json<WeightReview>(json).value();
            else
                weights->weights = VIWeights::fromStr(json);
        }
        
    }, &ptr->_network)).get();
    
    return weights;
}

std::string VINetwork::WeightReview::saved_value(const std::string& key) const {
    if(not weights._training_settings.contains(key)) {
        if(key == "individual_image_size") {
            if(weights.resolution().has_value()) {
                return Meta::toStr(Vec2(*weights.resolution()));
            }
            return "null";
        }
        if(key == "visual_identification_version")
            return weights._model_type;
    } else if(key == "individual_image_size") {
        return Meta::toStr(Meta::fromStr<Vec2>(weights._training_settings.at(key)));
    }
    return weights._training_settings.at(key);
}

void VINetwork::WeightReview::load(const std::set<std::string>& selected) const {
    auto ptr = instance();
    py::schedule(py::pack([&]() {
        if(status().busy)
            throw SoftException("VI is busy.");

        // Parse selected values into detached properties before replacing the active model.
        sprite::Map accepted;
        
        for(const auto& key : selected) {
            GlobalSettings::get(key).get().copy_to(accepted);
            accepted[key].get().set_value_from_string(saved_value(key));
        }
        
        auto request = review_request(weights.path());
        request["expected"] = glz::generic::object_t{
            {"weights", weights.to_json()}, {"changes", cvt2json(changes)}
        };
        
        auto result = py::run(module_name, "review_weights", request);
        if(result && result->is_string())
            throw SoftException(result->get_string());
        
        auto loaded = VIWeights::fromStr(glz::write_json(result.value()).value());
        GlobalSettings::write([&](Configuration& config) {
            for(const auto& key : selected)
                accepted[key].get().copy_to(config.values);
        });
        
        set_status(Status{.weights = std::make_shared<const VIWeights>(std::move(loaded))});
        
    }, &ptr->_network)).get();
}

void VINetwork::weights_moved(const std::map<std::string, std::string>& paths) {
    py::schedule([&paths](){
        auto ptr = instance();
        const auto current = status();
        if(auto it = current.weights ? paths.find(current.weights->path().str()) : paths.end();
           it != paths.end())
        {
            py::run(module_name, "set_weights_path", it->second);
            auto moved = std::make_shared<VIWeights>(*current.weights);
            moved->_path = it->second;
            std::lock_guard guard(ptr->_data_mutex);
            ptr->_status.weights = std::move(moved);
            ++ptr->_status.revision;
        }
    }).get();
}

std::future<void> VINetwork::probabilities(std::vector<cmn::Image::Ptr>&& images, callback_t&& callback) {
    return Python::schedule(PackagedTask{
        ._network = &_network,
        ._task = PromisedTask([images = std::move(images), callback = std::move(callback)]() mutable {
            set_variables(std::move(images), std::move(callback));
        }),
        ._can_run_before_init = false
    });
}

std::future<void> VINetwork::probabilities(std::vector<cmn::Image::SPtr>&& images, callback_t&& callback) {
    return Python::schedule(PackagedTask{
        ._network = &_network,
        ._task = PromisedTask([images = std::move(images), callback = std::move(callback)]() mutable {
            set_variables(std::move(images), std::move(callback));
        }),
        ._can_run_before_init = false
    });
}

void VINetwork::set_variables_internal(auto && images, callback_t && callback)
{
    py::check_correct_thread_id();
    
    try {
        ModuleProxy m(module_name, [&](ModuleProxy &){
            instance()->setup(true);
        });
        
        if(images.size() == 0) {
            Print("Empty images array.");
            callback(std::vector<std::vector<float>>{},std::vector<float>{});
            return;
        }
        
        m.set_variable("images", std::move(images));
        m.set_function("receive", std::move(callback));
        m.run("predict");
        m.unset_function("receive");
        m.unset_function("images");
        
    } catch(const SoftExceptionImpl& e) {
        FormatWarning("Runtime exception: ", e.what());
        throw;
    }
}

void VINetwork::set_variables(std::vector<cmn::Image::Ptr> && images, callback_t&& callback) {
    set_variables_internal(std::move(images), std::move(callback));
}

void VINetwork::set_variables(std::vector<cmn::Image::SPtr> && images, callback_t&& callback)
{
    set_variables_internal(std::move(images), std::move(callback));
}

bool VINetwork::train(std::shared_ptr<TrainingData> data,
                      const FrameRange& global_range,
                      TrainingMode::Class load_results,
                      uchar gpu_max_epochs,
                      bool dont_save,
                      float *worst_accuracy_per_class,
                      int accumulation_step)
{
    bool success = false;
    float best_accuracy_worst_class = worst_accuracy_per_class ? *worst_accuracy_per_class : -1;
    if(worst_accuracy_per_class)
        *worst_accuracy_per_class = -1;
    
    //! TODO: MISSING set progress to zero
    /*if(GUI::instance()) {
        GUI::work().set_progress("training", 0);
    }*/
    
    std::future<bool> future;
    
    // try doing everything in-memory without saving it
    if(load_results == TrainingMode::Restart)
        Print("Beginning training for ", data->size()," images.");
    else if(load_results == TrainingMode::Continue)
        Print("Continuing training (", data->size()," images)");
    else if(load_results == TrainingMode::Apply)
        Print("Just loading weights (", data->size()," images)");
    else if(load_results == TrainingMode::Accumulate)
        Print("Accumulating and training on more tracklets (", data->size()," images)");
    else
        throw U_EXCEPTION("Unknown training mode ",load_results," in train_internally");
    
    if(load_results == TrainingMode::Continue
       && _last_training_data != nullptr
       && !dont_save)
    {
        // we already have previous training data, but now we want to continue
        // see if they overlap. if they dont overlap, join the datasets
        
        if(_last_training_data->normalized() != data->normalized()) {
            FormatWarning("Cannot combine normalized and unnormalized datasets.");
            
        } else if(!_last_training_data->empty() && !data->empty()) {
            // the range is not empty for both, so we can actually compare
            auto strme = Meta::toStr(*data);
            auto strold = Meta::toStr(*_last_training_data);
            {
                
                // TODO: only merge those that dont overlap with anything else
                // they dont overlap -> join
                Print("Last training data (",strold,") does not overlap with new training data (",strme,"). Attempting to join them.");
                
                // check the accuracy of the given segment
                {
                    Print("Seems alright. Gonna merge now...");
                    data->merge_with(_last_training_data);
                }
            }
            
        } else {
            FormatWarning("There were no ranges set for one of the TrainingDatas.");
        }
    }
    
    if(!dont_save) {
        Print("Saving last training data ptr...");
        _last_training_data = data;
    }
    
    std::promise<bool> promise;
    future = promise.get_future();
    
    auto schedule = py::schedule(PackagedTask{
        ._network = &_network,
        ._task = PromisedTask([
            promise = std::move(promise),
            data, load_results,
            gpu_max_epochs,dont_save, &best_accuracy_worst_class,
                worst_accuracy_per_class, accumulation_step,
                &global_range, this]() mutable
         {
            try {
                //check_learning_module();
                
                std::vector<Idx_t> classes(data->all_classes().begin(), data->all_classes().end());
                auto joined_data = data->join_split_data();
                
                if(number_classes() > classes.size()) {
                    std::set<Idx_t> missing;
                    for(auto id : Tracker::identities()) {
                        if(std::find(classes.begin(), classes.end(), id) == classes.end())
                            missing.insert(id);
                    }
                    
                    //! abort training process since not all identities have been found
                    throw SoftException("Not all identities are represented in the training data (missing: ",missing,").");
                }
                
                //! decide whether to reload the network
                if(load_results == TrainingMode::Apply)
                    refresh_settings();
                if(load_results == TrainingMode::LoadWeights
                   || (load_results == TrainingMode::Apply && not VINetwork::status().has_weights()))
                {
                    load_weights_internal({});
                } else if(load_results == TrainingMode::Restart)
                    reinitialize_internal();
                
                py::set_variable("X", joined_data.training_images, module_name);
                py::set_variable("Y", joined_data.training_ids, module_name);
                
                if(joined_data.training_images.size() != joined_data.training_ids.size()) {
                    throw U_EXCEPTION("Training image array size ",joined_data.training_images.size()," != ids array size ",joined_data.training_ids.size(),"");
                }
                
                py::set_variable("X_val", joined_data.validation_images, module_name);
                py::set_variable("Y_val", joined_data.validation_ids, module_name);
                
                if(joined_data.validation_images.size() != joined_data.validation_ids.size()) {
                    throw U_EXCEPTION("Validation image array size ",joined_data.validation_images.size()," != ids array size ",joined_data.validation_ids.size(),"");
                }
                
                py::set_variable("global_tracklet", std::vector<long_t>{
                    global_range.empty() ? -1 : (long_t)global_range.start().get(),
                    global_range.empty() ? -1 : (long_t)global_range.end().get() }, module_name);
                py::set_variable("accumulation_step", (long_t)accumulation_step, module_name);
                py::set_variable("classes", classes, module_name);
                //py::set_variable("save_weights_after", false, module_name);
                //load_results != TrainingMode::Accumulate, module_name);
                
                auto current = settings();
                current.normalization = data->normalized();
                const auto image_size = network_image_size(current);
                Print("Pushing ", (joined_data.validation_images.size() + joined_data.training_images.size())," images (",FileSize((joined_data.validation_images.size() + joined_data.training_images.size()) * image_size.width * image_size.height * 4),") to python...");
                
                uchar setting_max_epochs = int(READ_SETTING(gpu_max_epochs, uchar));
                py::set_variable("max_epochs", uint64_t(gpu_max_epochs != 0 ? min(setting_max_epochs, gpu_max_epochs) : setting_max_epochs), module_name);
                py::set_variable("min_iterations", long_t(READ_SETTING(gpu_min_iterations, uchar)), module_name);
                py::set_variable("verbosity", uint32_t(READ_SETTING(gpu_verbosity, default_config::gpu_verbosity_t::Class)), module_name);
                
                const bool run_training = is_in(load_results, TrainingMode::Restart, TrainingMode::Continue, TrainingMode::Accumulate);
                const auto filename = run_training ? prepare_output_path() : network_path();
                py::set_variable("output_path", filename.str(), module_name);
                py::set_variable("run_training", run_training, module_name);
                py::set_variable("best_accuracy_worst_class", (float)best_accuracy_worst_class, module_name);
                best_accuracy_worst_class = -1;
                
                py::set_function("do_save_training_images", (std::function<bool()>)[]() -> bool {
                    return BOOL_SETTING(visual_identification_save_images);
                }, module_name);
                
                try {
                    {
                        std::lock_guard guard(_data_mutex);
                        _status.busy = true;
                    }
                    auto json = py::run(module_name, "start_learning", cvt2json(current));
                    VIWeights weights;

                    try {
                        auto str = glz::write_json(json).value();
                        weights = VIWeights::fromStr(str);
                    } catch(...) {
                        FormatWarning("Trying to parse JSON failed.");
                    }
                    
                    if (skip_function && skip_function())
                        throw SoftException("User skipped.");
                    
                    best_accuracy_worst_class = py::get_variable<float>("best_accuracy_worst_class", module_name);
                    
                    //if(!dont_save)
                    
                    if(weights.uniqueness().has_value()
                       && weights.uniqueness().value() > 0)
                    {
                        best_accuracy_worst_class = weights.uniqueness().value();
                    }
                    
                    {
                        std::lock_guard guard(_data_mutex);
                        if(run_training && weights.valid()) {
                            _status.weights = std::make_shared<const VIWeights>(std::move(weights));
                            ++_status.revision;
                        }
                        _status.busy = false;
                    }
                    
                    if(worst_accuracy_per_class && best_accuracy_worst_class > 0)
                        *worst_accuracy_per_class = best_accuracy_worst_class;
                    Print("best_accuracy_worst_class = ", best_accuracy_worst_class);
                    
                    {
                        LockGuard guard(w_t{}, "train_internally");
                        IndividualManager::transform_all([](auto, auto fish) {
                            fish->clear_recognition();
                        });
                    }
                    
                    //! TODO: MISSING probability clearing
                    {
                        /*std::unique_lock probs_guard(_probs_mutex);
                         if(!probs.empty()) {
                         FormatWarning("Re-trained network, so we'll clear everything...");
                         probs.clear();
                         }*/
                    }
                    
                    // save training data
                    file::Path ranges_path(filename.remove_extension());
                    ranges_path = ranges_path.str() + "_training.npz";
                    
                    std::vector<long_t> all_ranges;
                    std::vector<size_t> lengths;
                    std::vector<float> positions;
                    std::vector<float> frames;
                    std::vector<float> ids;
                    std::vector<uchar> images;
                    
                    Size2 resolution(-1);
                    
                    for(auto &d : data->data()) {
                        all_ranges.push_back(d->frames.start.get());
                        all_ranges.push_back(d->frames.end.get());
                        
                        //for(auto && [range, d] : data->data()) {
                        // save per fish
                        for(auto && [id, fish] : d->mappings) {
                            for(size_t i=0; i<fish.images.size(); ++i) {
                                if(resolution.width == -1) {
                                    resolution = Size2(fish.images.at(i)->cols, fish.images.at(i)->rows);
                                    
                                } else if(fish.images.at(i)->cols != resolution.width
                                          || fish.images.at(i)->rows != resolution.height)
                                {
                                    FormatExcept("Image dimensions of ",fish.images.at(i)->cols,"x",fish.images.at(i)->rows," are different from the others (",resolution.width,"x",resolution.height,") in training data for fish ",d->frames.start," in range [",d->frames.end,",%d].");
                                    promise.set_value(false);
                                    return;
                                }
                                
                                images.insert(images.end(), fish.images.at(i)->data(), fish.images.at(i)->data() + size_t(resolution.width * resolution.height));
                                ids.insert(ids.end(), id.get());
                                positions.insert(positions.end(), fish.positions.at(i).x);
                                positions.insert(positions.end(), fish.positions.at(i).y);
                                frames.insert(frames.end(), fish.frame_indexes.at(i).get());
                            }
                        }
                        //}
                    }
                    
                    if(is_in(load_results, TrainingMode::Continue, TrainingMode::Restart)
                       && !dont_save)
                    {
                        FileSize size(images.size());
                        auto ss = size.to_string();
                        Print("Images are ",ss," big. Saving to '",ranges_path.str(),"'.");
                        
                        cmn::npz_save(ranges_path.str(), "ranges", all_ranges.data(), { all_ranges.size() / 2u, 2u }, "w");
                        cmn::npz_save(ranges_path.str(), "positions", positions.data(), {positions.size() / 2u, 2u}, "a");
                        cmn::npz_save(ranges_path.str(), "ids", ids, "a");
                        cmn::npz_save(ranges_path.str(), "frames", frames, "a");
                        cmn::npz_save(ranges_path.str(), "images", images.data(), { ids.size(), (size_t)resolution.height, (size_t)resolution.width }, "a");
                    }
                    
                } catch(...) {
                    std::lock_guard guard(_data_mutex);
                    if(_status.busy) {
                        _status.busy = false;
                        ++_status.revision;
                    }
                    throw;
                }
                
                promise.set_value(true);
                
            } catch(const std::exception& ex) {
                FormatExcept("Exception: ", ex.what());
                promise.set_exception(std::current_exception());
            } catch(...) {
                promise.set_exception(std::current_exception());
            }
        }),
        ._can_run_before_init = false
        
    });

    try {
        //! check this future first, to catch first-level-exceptions.
        //! otherwise, the custom promise (moved to the callback) might
        //! already be destroyed!
        schedule.get();
        
        if (!future.valid())
            throw U_EXCEPTION("Future is invalid.");

        if(future.get()) {
            if(best_accuracy_worst_class != -1)
                DebugCallback("Success (train) with best_accuracy_worst_class = ", best_accuracy_worst_class, ".");
            else
                DebugCallback("Success (train) with unspecified accuracy (will only be displayed directly after training).");
            success = true;
        } else
            Print("Training the network failed (",best_accuracy_worst_class,").");
        
    } catch(const SoftExceptionImpl& e) {
        Print("Runtime error: ", e.what());
        throw;
    }
    
    return success;
}

std::vector<float> VINetwork::transform_results(
    const size_t N,
    std::vector<float> && indexes,
    std::vector<std::vector<float>> && values)
{
    std::vector<float> probs;
    const size_t M = FAST_SETTING(track_max_individuals);
    probs.resize(N * M);
    
    size_t i = 0;
    for(int64_t j=0; j<(int64_t)indexes.size(); ++j, ++i) {
        size_t idx = narrow_cast<size_t>(indexes.at((size_t)j));
        if(i < idx) {
            std::fill(probs.begin() + i * M, probs.begin() + idx * M, -1.f);
            i = idx;
        }
        
        std::move(values[idx].begin(), values[idx].end(), probs.begin() + idx * M);
    }
    
    return probs;
}

std::future<void> VINetwork::clear_caches() {
    return py::schedule(PackagedTask{
        ._network = instance() ? &instance()->_network : nullptr,
        ._task = PromisedTask([](){
            Python::ModuleProxy m(module_name, nullptr);
            m.run("clear_caches");
        })
    });
}

std::future<void> VINetwork::unload_weights() {
    return py::schedule(PackagedTask{
        ._network = instance() ? &instance()->_network : nullptr,
        ._task = PromisedTask([](){
            Python::ModuleProxy m(module_name, nullptr);
            m.run("unload_weights");
            
            VINetwork::set_status(Status{});
            
            unset_work_variables();
        })
    });
}

std::set<Idx_t> VINetwork::classes() {
    auto identities = IndividualManager::all_ids();
    assert(FAST_SETTING(track_max_individuals) == identities.size());
    return identities;
}

size_t VINetwork::number_classes() {
    return classes().size();
}

/*auto VINetwork::map1d(std::vector<std::vector<float>> && values, const std::vector<float> &indexes) {
}*/

/*auto && [indexes, values] = PythonIntegration::probabilities(images);
//auto str = Meta::toStr(values);

auto time = timer.elapsed();
Print("[GPU] ",dec<2>(values.size() / float(FAST_SETTING(track_max_individuals))),"/",images.size()," values returned in ",dec<2>(time * 1000),"ms");

this->stop_running();

{
    std::lock_guard<std::mutex> guard(_mutex);
    for(int64_t j=0; j<(int64_t)indexes.size(); ++j) {
        size_t i = narrow_cast<size_t>(indexes.at((size_t)j));
        probs[data[i].frame][data[i].blob.blob.blob_id()] = std::vector<float>(values.begin() + j * FAST_SETTING(track_max_individuals), values.begin() + (j + 1) * FAST_SETTING(track_max_individuals));
    }
}
*/

/*auto VINetwork::probabilities(std::vector<Image::Ptr>&& images, auto&& callback)
{
    
    namespace py = pybind11;
    using namespace py::literals;
    
    static std::mutex mutex;
    static std::vector<float> values, indexes;
    
    std::lock_guard<std::mutex> guard(mutex);
    values.clear();
    indexes.clear();
    
    try {
        //check_module(module_name);
        py::module module;
        
        {
            if (check_module(module_name))
                throw SoftException("Had to reload learn_static while in the training process. This is currently unsupported.");

            std::lock_guard<std::mutex> guard(module_mutex);
            if (!_modules.count(module_name))
                throw SoftException("Cannot find 'learn_static'.");

            module = _modules.find(module_name)->second;
        }
        
        module.attr("images") = images;
        / *module.def("receive", [&](py::array_t<float> x, py::array_t<float> idx) {
            std::vector<float> temporary;
            auto array = x.unchecked<2>();
            auto idxes = idx.unchecked<1>();
            
            Print("Copying ", array.size()," data");
            auto ptr = array.data(0,0);
            auto end = ptr + array.size();
            temporary.insert(temporary.end(), ptr, end);
            values = temporary;
            
            ptr = idxes.data(0);
            end = ptr + idxes.size();
            temporary.clear();
            temporary.insert(temporary.end(), ptr, end);
            indexes = temporary;
            x.release();
            idx.release();
            
        }, py::arg("x").noconvert(), py::arg("idx").noconvert());*/
    
        
        //module.attr("predict")();
        
        //module.attr("receive") = py::none();
        //module.attr("images") = py::none();
        //std::string str = utils::read_file("probs.py");
        //py::exec(str, py::globals(), *_locals);
        
        //(*_locals)["images"] = nullptr;
//}

}
