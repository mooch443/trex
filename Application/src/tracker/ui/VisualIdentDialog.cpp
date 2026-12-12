#include "VisualIdentDialog.h"
#include <tracking/LockGuard.h>
#include <python/PythonWrapper.h>
#include <core/TrackingSettings.h>
#include <ui/WorkProgress.h>
#include <tracking/TrainingData.h>
#include <ui/Accumulation.h>
#include <tracking/Output.h>
#include <tracking/Tracker.h>
#include <ui/Export.h>
#include <tracking/ConnectedTasks.h>
#include <core/IdentifiedTag.h>
#include <ui/Scene.h>
#include <misc/default_settings.h>
#include <ui/GuiSettings.h>
#include <gui/types/Checkbox.h>
#include <gui/types/StaticText.h>
#include <gui/types/Combobox.h>
#include <gui/LabeledField.h>

namespace cmn::gui::vident {
namespace py = Python;
using namespace track;

#if !COMMONS_NO_PYTHON
template<typename T>
concept AccumulateController = requires (T t) {
    { t.auto_quit((GUITaskQueue_t*)nullptr) };
    { t.auto_correct((GUITaskQueue_t*)nullptr, false) };
};

static bool check_global_tracklets_available(GUITaskQueue_t* gui, const std::vector<Range<Frame_t>>& global_tracklet_order) {
    auto display_error = [gui](auto message) {
        /// we have probably not set the number of individuals
        if(BOOL_SETTING(auto_train_on_startup)) {
            throw U_EXCEPTION(message);
            
        } else if(gui) {
            gui->enqueue([message = std::string(message)](IMGUIBase*, DrawStructure& graph){
                graph.dialog("Initialization of the training process failed.\n\n<red>"+settings::htmlify(message)+"</red>", "<sym>☣</sym> Error");
            });
            
        } else {
            FormatExcept(message);
        }
    };
    
    
    if(global_tracklet_order.empty()) {
        if(is_in(READ_SETTING(track_max_individuals, uint32_t), 1000u, 1024u, 0u)) {
            static constexpr const char message_concern[] = "You likely have not defined <c>track_max_individuals</c> properly yet. In order to figure out differences within the group, we first need to know how big the group is - please set the parameter, reanalyse the video with those settings and try again.";
            
            display_error(message_concern);
            
        } else {
            static constexpr const char message_concern[] = "It seems that no global tracklets have been found in your video. This may be because tracking is still in progress, or because tracking quality is not adequate (please refer to <a>https://trex.run/docs/</a> for more details), or because the number of individuals is not defined properly via the <c>track_max_individuals</c> parameter.";
            
            display_error(message_concern);
        }
        
        return false;
    }
    
    return true;
}

static bool tracking_setting(const std::string& key) {
    return key == "midline_invert" || key == "track_threshold";
}

static std::string weight_settings_summary(const vi::VIWeights& weights) {
    const auto& settings = weights._training_settings;
    std::string summary;
    
    if(weights.status() == vi::VIWeights::FINISHED
       && (   not settings.contains("individual_image_scale") 
           || not settings.contains("individual_image_normalization"))
      )
    {
        summary += "\n<c><orange>(legacy checkpoint)</orange></c>\n";
    } else
        summary += "\n";

    summary += "<small>";
    
    bool empty = true;
    if(auto size = weights.resolution();
       size && not settings.contains("individual_image_size"))
    {
        summary += "<c>individual_image_size" + settings::htmlify(Meta::toStr(Vec2(*size))) + "</c>";
        empty = false;
    }

    for(const auto& [key, value] : settings) {
        if(not empty)
            summary += " <sym>∙</sym> ";
        else empty = false;
        
        if(key == "individual_image_scale"
           && value == "null")
        {
            summary += "<c>individual_image_scale[<gray>fill</gray>]</c>";
        } else
            summary += "<c>"+key + "[" + settings::htmlify(value) + "]</c>";
    }
    summary += "</small>";
    return summary;
}

static void show_weight_settings(GUITaskQueue_t*,
                                 DrawStructure& graph,
                                 const py::VINetwork::WeightReview& review,
                                 bool has_tracks,
                                 std::function<void(const std::set<std::string>&)> load)
{
    const auto summary = weight_settings_summary(review.weights);
    auto selected = std::make_shared<std::set<std::string>>();
    auto dialog = graph.dialog([=](Dialog::Result r) {
        if(r == Dialog::OKAY)
            load(*selected);
    }, "Model (<c>"+escape_html(utils::ShortenText((std::string)review.weights.path(), 100))+"</c>) settings:\n" + summary + "\n\nListed below are relevant settings that differed when VI was trained last from what they are set to now. Clicking <c>Okay</c> accepts all selected parameters to be changed to model compatible values.",
       "Review VI model settings", "Apply", "Cancel");
    if(not dialog)
        return;

    std::vector<Layout::Ptr> rows;
    for(const auto& [key, value] : review.changes) {
        const bool tracking = tracking_setting(key);
        if(not tracking)
            selected->insert(key);
        
        auto line = key + " <red>" + escape_html(value) + "</red> <sym>🡲</sym> <green>" + escape_html(review.saved_value(key)) + "</green>";
        
        if(key == "individual_image_size" || key == "visual_identification_version") {
            rows.emplace_back(new StaticText(Str{"<b>(required)</b> " + line}, attr::Font_t{0.7, Style::Monospace}));
        } else {
            if(tracking && has_tracks)
                line += " (requires retracking)";
            auto box = derived_ptr<Checkbox>(new Checkbox(Str{line}, Checked{not tracking}, attr::Font_t{0.7, Style::Monospace}, FillClr{30,30,30,100}, attr::Size{100,35}));
            
            box->on_change([key = key, box = box.get(), selected, dialog = std::weak_ptr(*dialog), has_tracks]() {
                if(box->checked())
                    selected->insert(key);
                else
                    selected->erase(key);
                if(auto d = dialog.lock();
                   d)
                {
                    const bool retrack = has_tracks && std::ranges::any_of(*selected, tracking_setting);
                    d->set_okay_text(retrack ? "Apply and retrack" : "Apply");
                }
            });
            rows.push_back(box);
        }
        if(key == "individual_image_normalization" && not BOOL_SETTING(calculate_posture))
            rows.emplace_back(new StaticText(Str{"Posture normalization uses moments while posture calculation is disabled."}));
    }
    dialog.value()->set_custom_element(derived_ptr<VerticalLayout>(new VerticalLayout(std::move(rows), attr::Margins{5,5,5,5})));
}

static void queue_vi_action(GUITaskQueue_t* gui, const std::string& title, std::function<void()> action) {
    WorkProgress::add_queue(title, [gui, action = std::move(action)]() {
        try {
            action();
        } catch(const std::exception& error) {
            FormatError("VI initialization failed. Please check whether you are in the right python environment and check previous error messages: ", error.what());
            gui->enqueue([message = std::string(error.what())](auto, DrawStructure& graph) {
                graph.dialog("VI initialization failed. Please check the Python environment and previous errors.\n\n<red><i>"
                             + escape_html(message) + "</i></red>", "<sym>☣</sym> Error");
            });
        }
    });
}

static void load_reviewed_weights(const py::VINetwork::WeightReview& review, const std::set<std::string>& selected,
                                  const std::shared_ptr<VIController>& controller, const std::function<void()>& apply)
{
    auto tracker = controller->_tracker.lock();
    auto analysis = controller->_analysis.lock();
    if(not tracker || not analysis)
        return;

    review.load(selected);
    if(not std::ranges::any_of(selected, tracking_setting) || not tracker->frames().start_frame().valid()) {
        if(apply)
            apply();
        return;
    }

    analysis->set_paused(true).get();
    // A previous end-of-tracking task can already be queued when the video is paused.
    // Register the continuation when this reanalysis starts, after those tasks have finished.
    WorkProgress::add_queue("Reanalysing tracking", [controller, apply]() {
        auto tracker = controller->_tracker.lock();
        auto analysis = controller->_analysis.lock();
        if(not tracker || not analysis)
            return;
        tracker->_remove_frames(0_f);
        if(apply)
            controller->on_tracking_ended([apply]() {
                WorkProgress::add_queue("Applying VI", apply);
            });
        analysis->set_paused(false).get();
    });
}

static void review_weights(GUITaskQueue_t* gui, const std::shared_ptr<VIController>& controller,
                           std::shared_ptr<const py::VINetwork::WeightReview> review, std::function<void()> apply)
{
    using Lookup = py::VINetwork::WeightLookup;
    if(review->weights.loaded() || py::VINetwork::status().has_weights()) {
        auto result = py::VINetwork::get_available_weights(apply ? Lookup::Review : Lookup::ReviewFromDisk);
        if(not result)
            throw SoftException(result.error());
        review = std::make_shared<const py::VINetwork::WeightReview>(std::move(*result));
    }

    if(apply && review->weights.valid()) {
        apply();
        return;
    }
    if(review->weights.path().empty())
        throw SoftException("No VI model available to load.");

    auto load = [gui, controller, review, apply](const std::set<std::string>& selected) {
        queue_vi_action(gui, "Loading VI weights", [controller, review, apply, selected]() {
            load_reviewed_weights(*review, selected, controller, apply);
        });
    };
    if(review->changes.empty())
        load({});
    else
        gui->enqueue([controller, review, load, gui](auto, DrawStructure& graph) {
            if(auto tracker = controller->_tracker.lock())
                show_weight_settings(gui, graph, *review, tracker->frames().start_frame().valid(), load);
        });
}

static bool run_training(GUITaskQueue_t* gui, const std::shared_ptr<VIController>& controller,
                         TrainingMode::Class load, IMGUIBase* window = nullptr)
{
    WorkProgress::set_progress("Initializing VI...", 0);
    WorkProgress::set_item_abortable(true);

    try {
        auto video = controller->_video.lock();
        if(not video)
            throw SoftException("There was no video open.");
        auto tracker = controller->_tracker.lock();
        if(not tracker)
            throw SoftException("No tracker available.");

        auto global_tracklet_order = tracker->global_tracklet_order();
        if(gui && is_in(load, TrainingMode::Restart, TrainingMode::Continue)
           && not check_global_tracklets_available(gui, global_tracklet_order))
        {
            return false;
        }
        Accumulation::register_apply_callback(cmn::source_location::current(), CallbackType_t::AutoCorrect, [controller, gui](){
            Print("Finished. Auto correcting...");
            controller->on_apply_done();
            VIController::auto_correct(controller, gui, true);
        });
        Accumulation::register_apply_callback(cmn::source_location::current(), CallbackType_t::ProgressTracking, [controller](double percent){
            controller->on_apply_update(percent);
        });
        Accumulation acc(gui, std::move(tracker), std::move(video), std::move(global_tracklet_order), window, load);
        //if(current.valid())
        //    current.get();

        auto ret = acc.start();
        if (ret && BOOL_SETTING(auto_train_dont_apply)) {
            controller->auto_quit(gui);
        }

        //auto objects = acc.move_gui_objects();
        //assert(not acc._textarea.get());
        //assert(objects.textarea.get() != nullptr);

        SceneManager::enqueue(SceneManager::AlwaysAsync{}, acc.move_objects());
        SceneManager::enqueue(SceneManager::AlwaysAsync{}, [](){
            Print("Trying to give MPS another chance...");
            Python::VINetwork::clear_caches().get();
        });

        //assert(not objects.textarea.get());

        return ret;

    }
    catch (const SoftExceptionImpl& error) {
        if (BOOL_SETTING(auto_train_on_startup))
            throw U_EXCEPTION("VI training failed. ", no_quotes(error.what()));

        if(gui)
            gui->enqueue([message = std::string(error.what())](auto, DrawStructure& graph) {
                graph.dialog("VI training failed.\n\n<red><i>" + escape_html(message) + "</i></red>", "<sym>☣</sym> Error");
            });
        FormatError("VI training failed. See previous errors.");
        return false;
    }
}

void generate_training_data(GUITaskQueue_t* gui, bool force_load, std::shared_ptr<VIController> controller) {
    auto tracker = controller->_tracker.lock();
    if(not tracker)
        return;

    static constexpr const char message_concern[] =
        "Note that once visual identification (VI) training succeeds, the entire video will be retracked and any previous <i>manual_matches</i> overwritten. "
        "Save your configuration via <i>save config</i> (in the main menu) before proceeding. See <i>trex.run/docs</i> for details.\n\n"
        "Automatically generated results should always be manually validated (at least in samples). Hour-long training times or uniqueness values below chance often indicate suboptimal performance.";

    static constexpr const char message_no_weights[] =
        "<b>Training will start from scratch.</b>\n\n"
        "Ensure that all individuals are properly tracked using parameters like <i>track_threshold</i>, <i>track_max_speed</i>, and <i>track_size_filter</i>. "
        "Aim for a sufficient number of consecutively tracked frames without introducing misassignments. "
        "Click <i><sym>🎭</sym> Train VI</i> below to begin the process.";

    static constexpr const char preamble[] = "<b>A previously trained VI network is available.</b>";
    static constexpr const char message_weights_available[] =
        "\n\nYou can <i><sym>💻</sym> Apply VI</i> to use an existing VI network for ID calculation and auto-correction, <i><sym>🗘</sym> Retrain VI</i> to train a new network (and apply it), or <i><sym>🖪</sym> Load VI</i> to load a different VI model from disk (for transfer learning). "
        "If you previously applied a VI, saved the results, and loaded them here, you may also use <i><sym>👽</sym> Auto Correct</i> to fix identification errors based on prior predictions. This is useful if predictions were already made but the process was interrupted or tracklets changed after retracking.";
    
    using Lookup = py::VINetwork::WeightLookup;

    auto available_weights = py::VINetwork::get_available_weights(gui ? Lookup::Review : Lookup::Compatible);
    const auto review = std::make_shared<const py::VINetwork::WeightReview>(
        available_weights ? std::move(*available_weights) : py::VINetwork::WeightReview{});
    const auto& weights = review->weights;
    const auto avail = weights.loaded() || not weights.path().empty();
    const auto summary = weight_settings_summary(weights);
    const std::string message = (avail ?
                                 std::string(preamble)
                                    + (not weights.path().empty()
                                       ? "\n<i><str>\""+escape_html(weights.path().str())+"\"</str></i>"
                                       : (weights.loaded() ? "\n<i>From memory</i>" : ""))
                                    + " (<c>" + (weights._model_type.empty() ? "unknown model type" : weights._model_type) + "</c>)"
                                    + (weights.loaded() ? " <c>(loaded)</c>" : "")
                                    + (weights.uniqueness().has_value() && weights.uniqueness().value() >= 0
                                       ? " with <nr>" + dec<1>(weights.uniqueness().value() * 100).toStr() + "</nr><i>%</i> uniqueness."
                                       : "")
                                 + (summary.empty() ? "" : "\n" + summary)
                                 + std::string(message_weights_available)
                                 : std::string(message_no_weights))
        + (available_weights ? "" : "\n\n<red>" + escape_html(available_weights.error()) + "</red>")
        + "\n\n" + std::string(message_concern);
    
    if(gui) {
        gui->enqueue([gui, controller, avail, message, review, has_predictions = tracker->has_vi_predictions()](IMGUIBase* window, DrawStructure& graph) {
            using ButtonAction = std::pair<std::string, std::function<void()>>;
            std::vector<ButtonAction> buttons;
            auto fields = std::shared_ptr(std::make_unique<std::vector<std::unique_ptr<dyn::LabeledField>>>());
            auto train = [=]() { run_training(gui, controller, TrainingMode::Restart, window); };
            auto apply = [=]() { run_training(gui, controller, TrainingMode::Apply, window); };
            if(has_predictions)
                buttons.emplace_back("<sym>👽</sym> Auto Correct", [=]() { VIController::auto_correct(controller, gui, true); });
            if(avail) {
                buttons.emplace_back("<sym>💻</sym> Apply VI", [=]() mutable { review_weights(gui, controller, review, apply); });
                buttons.emplace_back("<sym>🗘</sym> Retrain VI", train);
                buttons.emplace_back("<sym>🖪</sym> Load VI", [=]() mutable { review_weights(gui, controller, review, {}); });
            } else
                buttons.emplace_back("<sym>🎭</sym> Train VI", train);
            buttons.emplace(buttons.begin() + 1, "<sym>⮿</sym> Close", nullptr);

            auto label = [&](size_t i) { return i < buttons.size() ? buttons[i].first : std::string(); };
            graph.dialog([gui, buttons, fields](Dialog::Result result) mutable {
                const auto index = static_cast<size_t>(result);
                if(index >= buttons.size() || not buttons[index].second)
                    return;
                queue_vi_action(gui, "training network", buttons[index].second);
            }, message, "Training mode", label(0), label(1), label(2), label(3), label(4));
        });
    } else {
        const auto mode = force_load ? TrainingMode::Apply : TrainingMode::Restart;
        if(not run_training(nullptr, controller, mode) && BOOL_SETTING(auto_train_on_startup))
            throw U_EXCEPTION("Using the network returned a bad code (false). See previous errors.");
        if(!force_load)
            FormatWarning("Weights will not be loaded. In order to load weights add 'load' keyword after the command.");
    }
        
    /*} else {
        if(force_load)
            FormatWarning("Cannot load weights, as no previous weights exist.");
        
        work().add_queue("training network", [fn](){
            if(!fn(TrainingMode::Restart)) {
                if(SETTING(auto_train_on_startup))
                    throw U_EXCEPTION("Using the network returned a bad code (false). See previous errors.");
            }
        });
    }*/
}


void training_data_dialog(GUITaskQueue_t* gui, bool force_load, std::function<void()> callback, std::shared_ptr<VIController> controller) {
    if(!py::python_available()) {
        auto message = py::python_available() ? "Recognition is not enabled." : "Python is not available. Check your configuration.";
        if(BOOL_SETTING(auto_train_on_startup))
            throw U_EXCEPTION(message);
        
        FormatWarning(message);
        return;
    }
    
    if(FAST_SETTING(track_max_individuals) == 1) {
        FormatWarning("Are you sure you want to train on only one individual?");
        //callback();
        //return;
    }
    
    WorkProgress::add_queue("initializing python...", [gui, force_load, callback, controller]()
    {
        /*
         auto task = std::async(std::launch::async, [](){
            cmn::set_thread_name("async::ensure_started");
            try {
                //py::init().get();
                Print("Initialization success.");
                
            } catch(...) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
                PD(gui).close_dialogs();
                
                std::string text;
#if defined(__APPLE__) && defined(__aarch64__)
                text = "Initializing Python failed. Most likely one of the required libraries is missing from the current python environment (check for keras and tensorflow). Since you are using an ARM64 Mac, you may need to install additional libraries.";
#else
                text = "Initializing Python failed. Most likely one of the required libraries is missing from the current python environment (check for keras and tensorflow).";
#endif
                
                auto message = text + "Python says: " + Python::init_error() + ".";
                FormatExcept(message.c_str());
                
                if(!SETTING(nowindow)) {
#if defined(__APPLE__) && defined(__aarch64__)
                    std::string command = "pip install --upgrade --force --no-dependencies https://github.com/apple/tensorflow_macos/releases/download/v0.1alpha3/tensorflow_macos-0.1a3-cp38-cp38-macosx_11_0_arm64.whl https://github.com/apple/tensorflow_macos/releases/download/v0.1alpha3/tensorflow_addons_macos-0.1a3-cp38-cp38-macosx_11_0_arm64.whl";
                    
                    text += "\n<i>" + escape_html(Python::init_error()) + "</i>";
                    text += "\n\nYou can run <i>"+command+"</i> automatically in the current environment by clicking the button below.";
                    
                    PD(gui).dialog([command](Dialog::Result r) {
                        if(r == Dialog::ABORT) {
                            // install
                            system(command.c_str());
                        }
                        
                    }, text, "Python initialization failure", "Do nothing", "Install macos-tensorflow");
#else
                    PD(gui).dialog(text, "Error");
#endif
                }
            }
        });*/
        //PythonIntegration::instance();
        
        auto analysis = controller->_analysis.lock();
        if(not analysis)
            return; /// called on deleted analysis
        
        bool before = analysis->is_paused();
        analysis->set_paused(true).get();
        
        auto tracker = controller->_tracker.lock();
        if(not tracker)
            return; /// deleted tracker
        
        DatasetQuality::update(*tracker);
        tracker->global_tracklet_order();
        
        try {
            generate_training_data(gui, force_load, controller);
        } catch(const SoftExceptionImpl& ex) {
            if(BOOL_SETTING(auto_train_on_startup)) {
                throw U_EXCEPTION("Aborting training data because an exception was thrown (",std::string(ex.what()),").");
            } else {
                if(gui) {
                    gui->enqueue([text = std::string(ex.what())](auto, DrawStructure& base) {
                        base.dialog("A Python exception occurred while opening the Visual Identification dialog:\n\n<red><i>" + escape_html(text) + "</i></red>", "Python Exception");
                    });
                }
                Print("Aborting training data because an exception was thrown (",std::string(ex.what()),").");
            }
        }
        
        if(!before)
            analysis->set_paused(false);
        
        callback();
    });
}

#else
void generate_training_data(GUITaskQueue_t*, bool, std::shared_ptr<VIController>) {
    throw SoftException("Visual identification requires Python.");
}

void training_data_dialog(GUITaskQueue_t*, bool, std::function<void()>, std::shared_ptr<VIController>) {
    throw SoftException("Visual identification requires Python.");
}
#endif

void VIController::auto_correct(std::shared_ptr<VIController> controller, GUITaskQueue_t* gui, bool force_correct) {
    if(gui && not force_correct) {
        gui->enqueue([controller = std::weak_ptr(controller), gui](IMGUIBase*, DrawStructure& graph){
            const char* message_only_ml = "Automatic correction uses machine learning based predictions to correct potential tracking mistakes. Make sure that you have trained the visual identification network prior to using auto-correct.\n<i>Apply and retrack</i> will overwrite your <key>manual_matches</key> and replace any previous automatic matches based on new predictions made by the visual identification network. If you just want to see averages for the predictions without changing your tracks, click the <i>review</i> button.";
            const char* message_both = "Automatic correction uses machine learning based predictions to correct potential tracking mistakes (visual identification, or physical tag data). Make sure that you have trained the visual identification network prior to using auto-correct, or that tag information is available.\n<i>Visual identification</i> and <i>Tags</i> will overwrite your <key>manual_matches</key> and replace any previous automatic matches based on new predictions made by the visual identification network/the tag data. If you just want to see averages for the visual identification predictions without changing your tracks, click the <i>Review VI</i> button.";
            const bool tags_available = tags::available();
            
            graph.dialog([controller, tags_available, gui](gui::Dialog::Result r) {
                if(r == Dialog::ABORT)
                    return;
                
                WorkProgress::add_queue("checking identities...", [controller, r, tags_available, gui]()
                {
                    if(r == Dialog::ABORT)
                        return;
                    
                    correct_identities(controller.lock(), gui, r != Dialog::SECOND, tags_available && r == Dialog::THIRD ? IdentitySource::QRCodes : IdentitySource::VisualIdent);
                });
                
            }, tags_available ? message_both : message_only_ml, "Auto-correct", tags_available ? "Apply visual identification" : "Apply and retrack", "Cancel", "Review VI", tags_available ? "Apply tags" : "");
        });
    } else {
        WorkProgress::add_queue("checking identities...", [controller = std::weak_ptr(controller), force_correct](){
            const bool tags_available = tags::available();
            correct_identities(controller.lock(), nullptr, force_correct, tags_available ? IdentitySource::QRCodes : IdentitySource::VisualIdent);
        });
    }
}

void VIController::correct_identities(std::shared_ptr<VIController> controller, GUITaskQueue_t* gui, bool force_correct, IdentitySource source)
{
    if(not controller)
        return;
    
    WorkProgress::add_queue("checking identities...", [controller = std::weak_ptr(controller), _tracker = controller->_tracker, _analysis = controller->_analysis, force_correct, source, gui](){
        auto tracker = _tracker.lock();
        if(not tracker) {
            FormatWarning("Called check identities on deleted tracker.");
            return;
        }
        
        tracker->check_tracklets_identities(force_correct, source, [](float x) {
            WorkProgress::set_percent(x);
        }, [controller, _analysis, source, gui, force_correct](const std::string&, const std::function<void()>& fn, const std::string&)
        {
            if(force_correct) {
                auto c = controller.lock();
                if(not c) {
                    FormatWarning("Deleted controller called.");
                    return;
                }
                
                c->on_tracking_ended([controller, source, gui](){
                    auto c = controller.lock();
                    if(not c) {
                        FormatWarning("Deleted controller called.");
                        return;
                    }
                    
                    correct_identities(c, gui, false, source);
                });
                
                if(auto analysis = _analysis.lock();
                   analysis)
                {
                    analysis->set_paused(false).get();
                }
            }
            
            fn();
        });
    });
}

void VIController::export_tracks() {
    bool before{true};
    if(auto analysis = _analysis.lock();
       analysis)
    {
        before = analysis->is_paused();
        analysis->set_paused(true).get();
    }
    
    auto video = _video.lock();
    if(auto tracker = _tracker.lock();
       video && tracker)
    {
        track::export_data(*video, *tracker, {}, {}, [](float p, std::string_view m) {
            if(not m.empty()) {
                WorkProgress::set_item((std::string)m);
            }
            if(p >= 0)
                WorkProgress::set_percent(p);
        });
    } else
        throw InvalidArgumentException("There was no video to export from.");
    
    if(auto analysis = _analysis.lock();
       not before && analysis)
    {
        analysis->set_paused(false).get();
    }
}

void VIController::auto_quit(GUITaskQueue_t* gui) {
    FormatWarning("Saving and quitting...");
    
    if(not BOOL_SETTING(auto_no_outputs)) {
        LockGuard guard(w_t{}, "saving and quitting");
        //PD(cache).deselect_all();
        auto video = _video.lock();
        
        if(auto task = READ_SETTING(task, default_config::TRexTask);
           task == default_config::TRexTask_t::convert)
        {
            settings::write_config(video.get(), true, gui);
        } else {
            FormatWarning("Not saving current configuration (only save it for conversion, but we have ", task,".");
        }
        //instance()->write_config(true);
        
        if(!BOOL_SETTING(auto_no_results)) {
            auto tracker = _tracker.lock();
            if(tracker) {
                Output::TrackingResults results(tracker);
                results.save();
            }
        } else {
            file::Path path = Output::TrackingResults::expected_filename();
            path = path.add_extension("meta");
            
            Print("Writing ",path.str()," meta file instead of .results");
            
            auto f = path.fopen("wb");
            if(f) {
                auto str = READ_SETTING(cmd_line, std::string)+"\n";
                f.write(str.data(), str.size());
            } else
                Print("Cannot write ",path.str()," meta file.");
        }
        
        try {
            export_tracks();
        } catch(const UtilsException&) {
            SETTING(error_terminate) = true;
        }
    }
    
    SETTING(auto_quit) = false;
    if(!BOOL_SETTING(terminate))
        SETTING(terminate) = true;
}

void VIController::auto_apply(std::shared_ptr<VIController> controller, GUITaskQueue_t *, std::function<void()> callback) {
    training_data_dialog(nullptr, true, callback, controller);
}

void VIController::auto_train(std::shared_ptr<VIController> controller, GUITaskQueue_t *, std::function<void()> callback) {
    training_data_dialog(nullptr, false, callback, controller);
}

}
