#include "DetectionTypes.h"

#include <core/GPURecognitionTypes.h>
#include <core/SoftException.h>
#include <file/DataLocation.h>
#include <misc/GlobalSettings.h>
#include <misc/CropOffsets.h>

using namespace cmn;

namespace track::detect {

namespace {
thread_local TemporaryClassNames* _active = nullptr;
}

TemporaryClassNames::TemporaryClassNames(std::function<yolo::names::owner_map_t()> lookup)
    : _lookup(std::move(lookup)), _previous(std::exchange(_active, this))
{
}

TemporaryClassNames::~TemporaryClassNames() {
    assert(_active == this);
    _active = _previous;
}

yolo::names::owner_map_t TemporaryClassNames::current() {
    return _active && _active->_lookup ? _active->_lookup() : yolo::names::owner_map_t{};
}

bool PredictionFilter::allowed(uint16_t clid) const {
    if(_inverted_from)
        return not cmn::contains(*_inverted_from, clid);
    if(detect_only.empty())
        return true;
    return cmn::contains(detect_only, clid);
}

std::string PredictionFilter::toStr() const {
    if(_inverted_from)
        return "-"+Meta::toStr(_inverted_from.value());
    return Meta::toStr(detect_only);
}

glz::generic PredictionFilter::to_json() const {
    return toStr(); /// we return a string here because it will include the - sign that is not valid JSON
}

std::vector<uint16_t> PredictionFilter::invert(const std::vector<uint16_t>& ids, const yolo::names::map_t& detect_classes) {
    std::vector<uint16_t> result;
    for(auto &[id, name] : detect_classes) {
        if(not cmn::contains(ids, id)
           && not cmn::contains(result, id))
        {
            result.push_back(id);
        }
    }
    return result;
}
std::optional<uint16_t> PredictionFilter::class_id_for(std::string_view search, const yolo::names::map_t& detect_classes) {
    for(auto &[id, name] : detect_classes) {
        if(utils::lowercase_equal_to(name, search)) {
            return id;
        }
    }
    
    return std::nullopt;
}
PredictionFilter PredictionFilter::fromStr(std::string_view sv) {
    const auto classes = GlobalSettings::read([](const Configuration& config) {
        const auto configured = config.values.at("detect_classes").value<blob::MaybeObjectClass_t>();
        if(configured && not configured->empty())
            return *configured;
        return TemporaryClassNames::current();
    });
    yolo::names::map_t detect_classes;
    for(const auto& [id, name] : classes)
        detect_classes.emplace(id, name);
    std::vector<uint16_t> only_detect;
    std::string decoded;
    
    if(utils::contains(sv, '\'') || utils::contains(sv, '"')) {
        decoded.reserve(sv.size());
        utils::fast_fromstr(decoded, sv);
        
        sv = std::string_view(decoded);
    }
    
    bool invert = false;
    if(utils::beginsWith(sv, '-')) {
        sv = sv.substr(1);
        invert = true;
    }
    
    auto parts = util::parse_array_parts(util::truncate(sv));
    for(auto& part : parts) {
        if(utils::is_number_string(part)) {
            only_detect.push_back(Meta::fromStr<uint16_t>(part));
        } else if(auto id = class_id_for(part, detect_classes);
                  id)
        {
            if(not cmn::contains(only_detect, *id))
                only_detect.push_back(*id);
        } else {
            throw InvalidArgumentException("Unknown detection class: ", part);
        }
    }
    
    if(invert) {
        return PredictionFilter{
            .detect_only = PredictionFilter::invert(only_detect, detect_classes),
            ._inverted_from = std::move(only_detect)
        };
    }
    
    return PredictionFilter{
        .detect_only = std::move(only_detect),
        ._inverted_from = std::nullopt
    };
    
}

std::string KeypointNames::toStr() const {
    if(not valid())
        return "null";
    return cmn::Meta::toStr(names.value());
}

glz::generic KeypointNames::to_json() const {
    if(not valid())
        return glz::generic::null_t{};
    return cvt2json(names.value());
}

std::optional<std::string> KeypointNames::name(size_t index) const {
    if(not names || not names->contains(index))
        return std::nullopt;
    return names.value().at(index);
}

std::string KeypointFormat::toStr() const {
    if(not valid())
        return "null";
    return "[" + cmn::Meta::toStr(n_points) + "," + cmn::Meta::toStr(n_dims) + "]";
}

glz::generic KeypointFormat::to_json() const {
    if(not valid())
        return glz::generic::null_t{};
    return { n_points, n_dims };
}

namespace yolo {

namespace names {

std::mutex names_mutex;
cmn::blob::MaybeObjectClass_t names_owner;
std::optional<map_t> easy_cp_names_reference;
std::optional<vec_t> easy_cp_names_vector;

cmn::CallbackFuture callbacks;

void check_callbacks() {
    static std::once_flag flag;
    std::call_once(flag, [](){
        if(callbacks)
            return;
        
        callbacks = GlobalSettings::register_callbacks({
            "detect_classes"
        }, [](auto) {
            std::unique_lock g(names_mutex);
            auto detect_classes = READ_SETTING(detect_classes, cmn::blob::MaybeObjectClass_t);
            if(not detect_classes) {
                names_owner = cmn::blob::ObjectClass_t{};
            } else {
                names_owner = detect_classes.value();
            }
            easy_cp_names_vector.reset();
            easy_cp_names_reference.reset();
        });
    });
}

const owner_map_t& raw_names() {
    
    //std::unique_lock g(names_mutex);
    return names_owner.value();
}

vec_t get_vector() {
    check_callbacks();
    
    /// check if the value already exists
    /// otherwise initialise it
    if(std::unique_lock g(names_mutex);
       easy_cp_names_vector.has_value())
    {
        return easy_cp_names_vector.value();
    }
    
    std::vector<std::string_view> cp;
    std::unique_lock g(names_mutex);

    if(names_owner.has_value()) {
        auto& names = raw_names();
        cp.reserve(names.size());
        
        for(auto &[key, value] : names)
            cp.emplace_back(value);
        
        easy_cp_names_vector = cp;
    } else {
        easy_cp_names_vector.reset();
    }

    return cp;
}

map_t get_map() {
    check_callbacks();
    
    /// check if the value already exists
    /// otherwise initialise it
    if(std::unique_lock g(names_mutex);
       easy_cp_names_reference.has_value())
    {
        return easy_cp_names_reference.value();
    }
    
    std::unique_lock g(names_mutex);
    if(names_owner.has_value()) {
        auto& names = raw_names();
        std::map<uint16_t, std::string_view> cp;
        
        for(auto &[key, value] : names)
            cp.emplace(key, value);
        
        easy_cp_names_reference = cp;
        return cp;
    } else {
        easy_cp_names_reference.reset();
        return {};
    }
}

std::optional<cmn::blob::Pose::Skeleton> get_skeleton(
      uint8_t clid,
      const std::optional<cmn::blob::Pose::Skeletons>& skeletons)
{
    if(not skeletons) {
        return std::nullopt;
    }
    
    auto map = detect::yolo::names::get_map();
    std::optional<blob::Pose::Skeleton> skeleton;
    if(auto it = map.find(clid);
       it != map.end())
    {
        auto name = (std::string)it->second;
        
        if(skeletons) {
            skeleton = skeletons->get(name);
        }
    }
    
    return skeleton;
}

}

bool is_valid_default_model(const std::string& filename) {
    static const std::regex pattern(
        "^"
        "("
            // Group 1: Versions 1 to 10 with 'v' required
            "(yolov([1-9]|10))"
            "|"
            // Group 2: Versions 11 and above without 'v'
            "(yolo("
                "1[1-9]\\d*"       // Versions 11-19, and numbers like 110, 119, etc.
                "|1\\d{2,}"        // Versions 100 and above starting with '1'
                "|[2-9]\\d+"       // Versions 20 and above starting with '2'-'9'
                "|\\d{3,}"         // Any version number with 3 or more digits
            "))"
        ")"
        "("
            "([blmnxsucet]|x6|sp|lu|mu|xu)" // Model size or variant
            "("
                "(\\d|[sn])+u"
                "|"
                "-(tinyu|cls|sppu|human|obb|oiv7|pose-p6|pose|seg|sem|v8loader|\\d+)+"
            ")?"
            "|"
            "(\\d|[sn])+u"
            "|"
            "-(tinyu|cls|sppu|human|obb|oiv7|pose-p6|pose|seg|sem|v8loader|\\d+)+"
        ")"
        "(\\.pt)?"
        "$"
    );
    return std::regex_match(filename, pattern);
}

std::string default_model() {
    return "yolo26n.pt";
}

std::vector<file::Path> detect_model_candidates(file::Path path) {
    std::vector<file::Path> result;
    if(path.empty() || path.is_absolute()) {
        result.emplace_back(file::DataLocation::parse("input", path));
        return result;
    }

    if(is_default_model(path) && not path.has_extension())
        path = path.add_extension("pt");

    result.emplace_back(path);
    result.emplace_back(file::DataLocation::parse("output", path));

    return result;
}

// A bare model name can also be a downloadable model identifier.
static file::Path available_model(const file::Path& path, const Configuration* map) {
    if(path.empty() || path.is_absolute())
        return file::DataLocation::parse("input", path, map);
    if(path.is_regular())
        return path;
    const auto input = file::DataLocation::parse("input", path, map);
    if(input.is_regular())
        return input;
    const auto output = file::DataLocation::parse("output", path, map);
    return output.is_regular() ? output : path;
}

file::Path current_detect_model_path(const Configuration* source) {
    if(not source)
        return GlobalSettings::read([](const Configuration& config) { return current_detect_model_path(&config); });
    auto path = source->values.value_with_default("detect_model", file::Path{});
    
    if(is_default_model(path) && not path.has_extension())
        path = path.add_extension("pt");

    return available_model(path, source);
}

file::Path current_region_model_path(const Configuration* source) {
    if(not source)
        return GlobalSettings::read([](const Configuration& config) { return current_region_model_path(&config); });
    auto path = source->values.value_with_default("region_model", file::Path{});
    return available_model(path, source);
}

bool valid_model(const file::Path& path, const file::FilesystemInterface& fs) {
    if(is_default_model(path))
        return true;
    
    if(fs.exists(path)
       && (path.has_extension("pt") || path.has_extension("pth")))
        return true;
    
    return false;
}

bool is_default_model(const file::Path& path) {
    return is_valid_default_model(path.str());
}

}

glz::generic DetectResolution::to_json() const {
    return { height, width };
}
std::string DetectResolution::toStr() const {
    return "[" + Meta::toStr(height) + "," + Meta::toStr(width) + "]";
}

ObjectDetectionType_t detection_type() {
    return READ_SETTING(detect_type, ObjectDetectionType_t);
}
ObjectDetectionFormat_t detection_format() {
    return READ_SETTING(detect_format, ObjectDetectionFormat_t);
}

Size2 DetectResolution::padded_size(Size2 source, uint16_t step) const {
    // RF-DETR fits the longest edge, then pads each dimension to a model block.
    if(source.empty() || not step)
        return Size2(width, height);

    const double scale = double(width) / std::max(source.width, source.height);
    return source.map([=](auto length) {
        const int pixels = std::max(1, int(std::round(length * scale)));
        return (pixels + step - 1) / step * step;
    });
}

Size2 get_model_image_size(const ModelConfig* model, Size2 source_size) {
    if(model && model->resize_step) {
        if(source_size.empty()) {
            // Match AbstractBaseVideoSource's integer resize and crop before the first frame.
            const cv::Size scaled = READ_SETTING(meta_video_size, Size2) * READ_SETTING(meta_video_scale, float);
            const cv::Rect crop = READ_SETTING_WITH_DEFAULT(crop_offsets, CropOffsets{}).toPixels(Size2(scaled));
            source_size = Size2(crop.size());
        }
        return model->trained_resolution.padded_size(source_size, model->resize_step);
    }

    const auto crop_offsets = READ_SETTING_WITH_DEFAULT(crop_offsets, CropOffsets{});
    const auto detect_resolution = READ_SETTING(detect_resolution, track::detect::DetectResolution);
    const auto meta_video_size = crop_offsets.toPixels(READ_SETTING(meta_video_size, Size2)).size();
    
    if(detection_type() == ObjectDetectionType::background_subtraction) {
        return meta_video_size;
    } else if(detection_type() == ObjectDetectionType::precomputed) {
        return meta_video_size;
    } else if(detection_type() == ObjectDetectionType::sam3) {
        const float ratio = meta_video_size.height / meta_video_size.width;
        return Size2(detect_resolution.width, ratio * detect_resolution.height);
        
    } else if (detection_type() == ObjectDetectionType::yolo) {
        const auto region_resolution = READ_SETTING(region_resolution, track::detect::DetectResolution);

        if(BOOL_SETTING(detect_requires_exact_input_size)) {
            return Size2(detect_resolution.width, detect_resolution.height);
        }
        
        Size2 size;
        const double ratio = double(meta_video_size.height) / double(meta_video_size.width);
        if (region_resolution.width > 0 && not READ_SETTING(region_model, file::Path).empty()) {
            const auto max_w = max((float)detect_resolution.width, (float)region_resolution.width * 2);
            size = Size2(max_w, ratio * max_w);
            size = meta_video_size;//.div(4);
        }
        else
            size = Size2(detect_resolution.width, ratio * detect_resolution.height);
        
        //Print("Using a resolution of meta_video_size = ", meta_video_size, " and detect_resolution = ", detect_resolution, " and region_resolution = ", region_resolution," gives a model image size of ", size);
        //return meta_video_size.div(2);
        return size.map(roundf);
    }
    else {
        return Size2(detect_resolution.width, detect_resolution.height);
    }
}

std::string Keypoint::toStr() const {
    return "Keypoint<" + Meta::toStr(bones) + ">";
}

const Bone& Keypoint::bone(size_t index) const {
    if (index >= bones.size()) {
        throw SoftException("Index ", index, " out of bounds for array of size ", bones.size(), ".");
    }
    return bones[index];
}

blob::Pose Keypoint::toPose(float threshold) const {
    std::vector<blob::Pose::Point> coords;
    coords.reserve(bones.size());
    for (auto& b : bones) {
        if(b.valid()) {
            auto& point = coords.emplace_back(b.x, b.y, false);
            point.set_visible(point.valid() && b.is_visible(threshold));
        } else
            coords.emplace_back(0, 0, false);
    }
    return blob::Pose{
        .points = std::move(coords)
    };
}

}

namespace track::vi {

std::string VIWeights::toStr() const {
    return glz::write_json(to_json()).value();
}

glz::generic VIWeights::to_json() const {
    glz::generic json = std::initializer_list<std::pair<const char*, glz::generic>>{
        {"path", _path.to_json()},
        {"uniqueness", cmn::cvt2json(_uniqueness)},
        {"loaded", _loaded},
        {"status", _status},
        {"modified", cmn::cvt2json(_modified)},
        {"resolution", _resolution ? glz::generic{_resolution->width, _resolution->height} : nullptr},
        {"num_classes", cmn::cvt2json(_num_classes)},
        {"model_type", _model_type},
        {"training_settings", cmn::cvt2json(_training_settings)}
    };
    return json;
}

VIWeights VIWeights::fromStr(const std::string &str)
{
    VIWeights weights;
    //auto s = Meta::fromStr<std::string>(str);
    auto error = glz::read_json(weights, str);
    if(error != glz::error_code::none) {
        std::string descriptive_error = glz::format_error(error, str);
        throw U_EXCEPTION("Error loading VIWeights from JSON:\n", no_quotes(descriptive_error)," full json: ", no_quotes(str));
    }

    //weights._path = unescape(weights._path.str());
    return weights;
}

}
