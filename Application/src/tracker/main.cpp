#include <commons.pc.h>
#ifndef WIN32
__attribute__((constructor))
static void early_env_setup() {
    cmn::utf8loc::enable_utf8();
    setenv("KMP_DUPLICATE_LIB_OK", "TRUE", 1);
}
#else
#pragma section(".CRT$XCU", read)
__declspec(allocate(".CRT$XCU"))
static void (*windowsEarlyEnvSetup)(void) = []() {
    cmn::utf8loc::enable_utf8();
    SetEnvironmentVariable("KMP_DUPLICATE_LIB_OK", "TRUE");
    return;
};
#endif

#include <core/indicators.h>
#include <gui/DrawStructure.h>
#include <gui/Dispatcher.h>
#include <gui/IMGUIBase.h>
#include <gui/LabeledField.h>
#include <gui/SFLoop.h>
#include <gui/types/Button.h>
#include <video/VideoSource.h>
#include <pv.h>
#include <python/PythonWrapper.h>
#include <misc/CommandLine.h>
#include <file/DataLocation.h>
#include <core/default_config.h>
#include <core/TileBuffers.h>
#include <tracking/Tracker.h>
#include <tracking/IndividualManager.h>
#include <processing/PixelTree.h>
#include <ui/GUICache.h>
#include <gui/types/Dropdown.h>
#include <gui/types/Textfield.h>
#include <gui/types/List.h>
#include <gui/DynamicGUI.h>
#include <GitSHA1.h>
#include <grabber/misc/Webcam.h>
#include <opencv2/core/utils/logger.hpp>
#include <python/Detection.h>

#include <core/TaskPipeline.h>
#include <ui/Scene.h>

#include <core/AbstractVideoSource.h>
#include <core/TerminalProgress.h>
#include <core/VideoVideoSource.h>
#include <core/WebcamVideoSource.h>

#include <ui/LoadingScene.h>
#include <ui/ConvertScene.h>
#include <ui/StartingScene.h>
#include <ui/SettingsScene.h>
#include <ui/TrackingSettingsScene.h>
#include <ui/TrackingScene.h>
#include <ui/DetectAnnotationScene.h>
#include <ui/TrackingState.h>
#include <ui/WorkProgress.h>
#include <ui/Accumulation.h>
#include <ui/Segmenter.h>
#include <tracking/OutputLibrary.h>
#include <tracking/Output.h>

//#include <python/YOLO.h>
//#include <python/Yolo7InstanceSegmentation.h>
//#include <python/Yolo7ObjectDetection.h>

#include <file/PathArray.h>
#include <core/SettingsInitializer.h>
#include <ui/RecentItems.h>

#include <signal.h>
#include <misc/default_settings.h>

#if !COMMONS_NO_PYTHON
#include <ui/CheckUpdates.h>
#endif

#include <ui/GuiSettings.h>
#include <ui/Terminal.h>
#include <ui/CalibrateScene.h>

using namespace gui;

namespace ind = indicators;
using namespace default_config;

bool wants_to_load{false};
bool pause_stuff{false};

std::mutex python_runtime_warning_mutex;
std::queue<std::string> python_runtime_warnings;

void queue_python_runtime_warning(std::string message) {
    std::lock_guard guard(python_runtime_warning_mutex);
    python_runtime_warnings.emplace(std::move(message));
}

std::optional<std::string> next_python_runtime_warning() {
    std::lock_guard guard(python_runtime_warning_mutex);
    if(python_runtime_warnings.empty())
        return std::nullopt;

    auto message = std::move(python_runtime_warnings.front());
    python_runtime_warnings.pop();
    return message;
}

static_assert(_has_tostr_method<file::Path>, "Expecting Path to have toStr");

void save_rst_files() {
    std::string rst;
    GlobalSettings::read([&rst](const Configuration& config) {
        rst = cmn::settings::help_restructured_text("TRex parameters", config, "", "", "", AccessLevelType::STARTUP);
    });
    
    file::Path path = file::DataLocation::parse("output", "parameters_trex.rst");
    auto f = path.fopen("wb");
    if(!f)
        throw U_EXCEPTION("Cannot open ",path.str());
    f.write(rst.data(), rst.length());
    
    //printf("%s\n", rst.c_str());
    Print("Saved at ",path,".");
}

TRexTask determineTaskType() {
    return GlobalSettings::read([](const Configuration& config) -> TRexTask {
        const auto requested = config.at("source").value<file::PathArray>();
        const bool camera = settings::is_camera_source(requested);
        const auto source = camera ? requested : requested.resolve_if();
        if(source.empty_or_invalid())
            return TRexTask_t::none;
        
        /// if we have a single file with no extension and it's not a camera source, assume tracking task
        /// we can't technically know, its just a special case to accept "-i video" because we're being nice.
        if(not camera && not requested.contains_patterns() && source.has_single_match()
           && not source[0].has_extension())
        {
            return TRexTask_t::track;
        }

        /// Try to see what a .pv file path would look like with our current settings, then
        /// we can see if it exists and open it if it does.
        /// Otherwise we'd have to convert again.
        const auto pv = settings::resolve_recording_path(config, source);
        
        /// if we have the pv file, open it for tracking, otherwise we will need to convert the source video file first
        /// but force tracking if we have a single pv file. dont try to turn it into a conversion task when this
        /// is clearly not what we meant.
        if(pv.is_regular() || (not camera && source.has_single_match("pv")))
            return TRexTask_t::track;

        /// last resort, try to convert this bs
        return TRexTask_t::convert;
    });
}

void check_pause() {
    if(not pause_stuff)
        return;
    
    pause_stuff = false;
    
    terminal::open_terminal();
}

void launch_gui(std::future<void>& f) {
    gui::dyn::LabeledPathArray::set_literal_value_filter([](std::string_view parameter, std::string_view text) {
        return is_in(parameter, "source", "meta_source_path") && settings::is_camera_source(text);
    });
    IMGUIBase base(cmn::settings::window_title(), {1024,850}, [&, ptr = &base](DrawStructure&)->bool {
        UNUSED(ptr);
        //graph.draw_log_messages(Bounds(Vec2(0, 80), graph.dialog_window_size()));
        return true;
    }, [ptr = &base](DrawStructure&g, Event e) {
        if(not SceneManager::getInstance().on_global_event(e)) {
            if(e.type == EventType::KEY) {
                if(e.key.code == Keyboard::Escape) {
                    SETTING(terminate) = true;
                }
                
            } else if(e.type == EventType::WINDOW_RESIZED) {
                auto h = max(10u, g.height());
                auto w = max(10u, g.width());
#if defined(WIN32)
                Float2_t dpi = 1_F;
#else
                Float2_t dpi = ptr->dpi_scale();
#endif
                assert(not std::isinf(dpi));
                auto min_width = 1350_F * dpi;
                auto min_height = 1024_F * dpi;
                
                auto scale = max(0.9_F, sqrt(min_width / w));
                auto yscale = max(0.9_F, sqrt(min_height / h));
                
                SETTING(gui_interface_scale) = Float2_t(yscale > scale ? yscale : yscale);
                //Print("scale=",scale, " yscale=",yscale, " w=",w," h=",h, " dpi=", dpi, " (", ptr->dpi_scale(), ")");
            }
        }
    });
    
#if !COMMONS_NO_PYTHON
    CheckUpdates::init(base.graph().get());
#endif
    
    /**
     * Get the SceneManager instance and register all scenes
     */
    auto& manager = SceneManager::getInstance();
    WorkProgress::instance().start();
    
    std::unique_ptr<Segmenter> segmenter;
    std::atomic<bool> errored_out{false};
    
    ConvertScene converting(base, [&](ConvertScene& scene){
        auto on_eof = [&manager, &errored_out, &segmenter](IMGUIBase*, DrawStructure&) {
            if(errored_out) {
                return;
            }
            
            const bool auto_quit = BOOL_SETTING(auto_quit);
            const bool auto_train = BOOL_SETTING(auto_train);
            const bool terminate = BOOL_SETTING(terminate);
            if (auto_quit && not auto_train) {
                if (not terminate)
                    SETTING(terminate) = true;
            }
            else {
                if(not terminate) {
                    thread_print("Segmenter terminating and switching to tracking scene: ", segmenter->output_file_path());
                    if(READ_SETTING(gui_frame, Frame_t).valid())
                        SETTING(gui_frame) = SETTING(gui_frame).value<Frame_t>().try_sub(10_f);
                
                    TrackingScene::request_load();
                    manager.set_active("tracking-scene");
                }
            }
        };
        segmenter = std::make_unique<Segmenter>(
        [on_eof] { SceneManager::enqueue(on_eof); },
        [&manager, &errored_out](std::string error) {
            if(BOOL_SETTING(nowindow))
                throw U_EXCEPTION("Error converting: ", error);
            
            errored_out = true;
            
            manager.set_switching_error(error);
            /*if(manager.last_active())
                manager.set_active(manager.last_active());
            else*/ manager.set_active("starting-scene");
        });

        if(f.valid())
            f.get();
        
        errored_out = false;
        scene.set_segmenter(segmenter.get());
        
        // on activate
        if(not segmenter->output_size().empty())
            base.graph()->set_size(Size2(1024, segmenter->output_size().height / segmenter->output_size().width * 1024));
        
    }, [&](auto&){
        // on deactivate
        segmenter = nullptr;
    });
    manager.register_scene(&converting);

    StartingScene start{ base };
    manager.register_scene(&start);
    manager.set_fallback(start.name());
    
    TrackingScene tracking_scene{ base };
    manager.register_scene(&tracking_scene);
    if(wants_to_load) {
        wants_to_load = false;
        tracking_scene.request_load();
    }
    
    SettingsScene settings_scene{ base };
    manager.register_scene(&settings_scene);
    TrackingSettingsScene tsettings_scene{ base };
    manager.register_scene(&tsettings_scene);
    
    DetectAnnotationScene detect_annotations{base};
    manager.register_scene(&detect_annotations);
    
    CalibrateScene calibrate{base};
    manager.register_scene(&calibrate);

    LoadingScene loading(base, file::DataLocation::parse("output", "."), ".pv", [](const file::Path&, std::string) {
        }, [](const file::Path&, std::string) {

        });
    manager.register_scene(&loading);
    
    sprite::Map cmd_options;
    CommandLine::instance().load_settings(cmd_options);
    
    using namespace default_config;
    std::unordered_map<TRexTask, Scene*> task_scenes {
        { TRexTask_t::none, &start },
		{ TRexTask_t::convert, &converting },
		{ TRexTask_t::track, &tracking_scene },
        { TRexTask_t::annotate, &detect_annotations },
        { TRexTask_t::rst, &start }
	};

    const auto task = READ_SETTING(task, TRexTask);
    const auto source = READ_SETTING(source, file::PathArray);
    if(settings::video_source_error(source)) {
        manager.set_active(&settings_scene);
    } else if(task == TRexTask_t::none) {
        TRexTask taskType = determineTaskType();
        settings::load(settings::LoadContext{
            .source = source,
            .filename = READ_SETTING(filename, file::Filename).path(),
            .task = taskType,
            .type = READ_SETTING(detect_type, track::detect::ObjectDetectionType_t),
            .quiet = false
        });
        manager.set_active(task_scenes[taskType]);
        
    } else if(task == TRexTask_t::rst) {
        save_rst_files();
        manager.set_active(&start);
        
    } else {
        if (auto it = task_scenes.find(task);
            it != task_scenes.end())
        {
            if(it->second == &converting) {
                settings::load(settings::LoadContext{
                    .source = source,
                    .filename = READ_SETTING(filename, file::Filename).path(),
                    .task = TRexTask_t::convert,
                    .type = READ_SETTING(detect_type, track::detect::ObjectDetectionType_t),
                    .source_map = cmd_options
                });
                
                /// if we explicitly set -task convert, we want to force the override
                ConvertScene::force_start_over.set(true);
                
            } else if(it->second == &tracking_scene) {
                settings::load(settings::LoadContext{
                    .source = source,
                    .filename = READ_SETTING(filename, file::Filename).path(),
                    .task = TRexTask_t::track,
                    .type = READ_SETTING(detect_type, track::detect::ObjectDetectionType_t),
                    .source_map = cmd_options
                });
                
            } else {
                settings::load(settings::LoadContext{
                    .task = TRexTask_t::none,
                    .type = READ_SETTING(detect_type, track::detect::ObjectDetectionType_t),
                    .quiet = true
                });
            }
            
            manager.set_active(it->second);
        }
        else {
            settings::load(settings::LoadContext{
                .task = TRexTask_t::none,
                .type = READ_SETTING(detect_type, track::detect::ObjectDetectionType_t),
                .quiet = true
            });
            manager.set_active(&start);
        }
	}
    
    base.platform()->set_icons({
        //file::DataLocation::parse("app", "gfx/"+READ_SETTING(app_name, std::string)+"_16.png"),
        file::DataLocation::parse("app", "gfx/"+READ_SETTING(app_name, std::string)+"_32.png"),
        file::DataLocation::parse("app", "gfx/"+READ_SETTING(app_name, std::string)+"_48.png"),
        file::DataLocation::parse("app", "gfx/"+READ_SETTING(app_name, std::string)+"_64.png"),
        file::DataLocation::parse("app", "gfx/"+READ_SETTING(app_name, std::string)+"_128.png"),
        file::DataLocation::parse("app", "gfx/"+READ_SETTING(app_name, std::string)+"_256.png")
    });
    
    gui::SFLoop loop(*base.graph(), &base, [&](gui::SFLoop&, LoopStatus) {
        if(f.valid()
           && cmn::is_future_ready(f))
        {
            try {
                f.get();
            } catch(const std::exception& ex) {
                SceneManager::set_switching_error(ex.what());
            }
        }
        manager.update(&base, *base.graph());

        if(not base.graph()->has_open_dialogs()) {
            if(auto warning = next_python_runtime_warning()) {
                base.graph()->dialog(
                    settings::htmlify(*warning),
                    "<sym>⚠</sym> GPU acceleration unavailable"
                );
            }
        }
        
        check_pause();
    });
    
    manager.clear();
    
    WorkProgress::stop();
    
#if !COMMONS_NO_PYTHON
    CheckUpdates::cleanup();
#endif
    
    base.graph()->root().set_stage(nullptr);
}

void panic(const char *fmt, ...) {
    CrashProgram::crash_pid = std::this_thread::get_id();
    
    printf("\033[%02d;%dmPanic ", 0, 0);

    char buf[50];
    va_list argptr;
    va_start(argptr, fmt);
    vsnprintf(buf, sizeof(buf), fmt, argptr);
    va_end(argptr);
    fprintf(stderr, "%s", buf);
    exit(-1);
}

#if !defined(WIN32) && !defined(__EMSCRIPTEN__)
/*static void dumpstack(void) {
    void *array[20];
    auto size = backtrace(array, 20);
    backtrace_symbols_fd(array, size, STDERR_FILENO);
}*/

struct sigaction sigact;

static void signal_handler(int sig) {
    if (sig == SIGHUP) panic("FATAL: Program hanged up\n");
    if (sig == SIGSEGV || sig == SIGBUS){
        //dumpstack();
        panic("FATAL: %s Fault. Logged StackTrace\n", (sig == SIGSEGV) ? "Segmentation" : ((sig == SIGBUS) ? "Bus" : "Unknown"));
    }
    if (sig == SIGQUIT) {
        //panic("QUIT signal ended program\n");
        pause_stuff = true;
    }
    if (sig == SIGKILL) panic("KILL signal ended program\n");
    if(sig == SIGINT) {
        SETTING(auto_quit) = false;
        
        if(not BOOL_SETTING(error_terminate))
            SETTING(error_terminate) = true;
        if(not BOOL_SETTING(terminate)) {
            SETTING(terminate) = true;
            Print("Waiting for video to close.");
        }
            //std::this_thread::sleep_for(1ms);
    }
}
#elif defined(WIN32)
BOOL WINAPI consoleHandler(DWORD signal_code) {
    if (signal_code == CTRL_C_EVENT) {
        if (BOOL_SETTING(auto_quit))
            SETTING(auto_quit) = false;
		if (not BOOL_SETTING(error_terminate))
		    SETTING(error_terminate) = true;
        if (!BOOL_SETTING(terminate)) {
            SETTING(terminate) = true;
            Print("Waiting for video to close.");
			return TRUE;
        }
        else
            FormatExcept("Pressing CTRL+C twice immediately stops the program in an undefined state.");
    }

    return FALSE;
}

extern "C" __declspec(dllexport)
void RehookConsoleHandler() {
    // re-register the original handler
    SetConsoleCtrlHandler(consoleHandler, TRUE);
}
#endif

void init_signals() {
    CrashProgram::main_pid = std::this_thread::get_id();
    
#if !defined(WIN32) && !defined(__EMSCRIPTEN__)
    sigact.sa_handler = signal_handler;
    sigemptyset(&sigact.sa_mask);
#if defined(SV_INTERRUPT)
    sigact.sa_flags = SV_INTERRUPT;
#else
    sigact.sa_flags = 0; // fallback when no portable flag exists
#endif
    sigaction(SIGINT, &sigact, (struct sigaction *)NULL);
    
    sigaddset(&sigact.sa_mask, SIGSEGV);
    sigaction(SIGSEGV, &sigact, (struct sigaction *)NULL);

    sigaddset(&sigact.sa_mask, SIGBUS);
    sigaction(SIGBUS, &sigact, (struct sigaction *)NULL);
    
    sigaddset(&sigact.sa_mask, SIGQUIT);
    sigaction(SIGQUIT, &sigact, (struct sigaction *)NULL);
    
    sigaddset(&sigact.sa_mask, SIGHUP);
    sigaction(SIGHUP, &sigact, (struct sigaction *)NULL);
    
    sigaddset(&sigact.sa_mask, SIGKILL);
    sigaction(SIGKILL, &sigact, (struct sigaction *)NULL);
#elif defined(WIN32)
    SetConsoleCtrlHandler(consoleHandler, TRUE);
#endif
}

std::string start_tracking(std::future<void>& f) {
    const auto filename = settings::resolve_recording_path();
    if(not filename.is_regular())
        throw U_EXCEPTION("Cannot open PV recording ", filename, " for source ", READ_SETTING(source, file::PathArray), ".");
    if(READ_SETTING(filename, file::Filename).path().empty())
        SETTING(filename) = file::Filename(filename.remove_extension().filename());
    
    std::atomic<bool> terminate{false};
    TrackingState state{nullptr, filename};
    std::function<void()> fn = [&](){
        terminate = true;
    };
    
    if(BOOL_SETTING(auto_train)) {
        state.add_apply_callback([&](){
            state.add_tracking_callback(fn);
            state.analysis->set_paused(false).get();
        });
    } else {
        state.add_tracking_callback(fn);
    }
    
    state.init_video();
    
    {
        auto current_defaults_with_config = GlobalSettings::read([](const sprite::Map&, const sprite::Map& with_config) {
            return with_config;
        });
        
        RecentItems::open(READ_SETTING(source, file::PathArray), current_defaults_with_config);
    }
    
    if(wants_to_load) {
        wants_to_load = false;
        state.load_state(nullptr, Output::TrackingResults::expected_filename()).get();
    }
    
    //! get the python init future at this point
    if(f.valid())
        f.get();
    
    while(not terminate
          && not BOOL_SETTING(terminate)
          && not BOOL_SETTING(error_terminate))
    {
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    /// Asynchronous startup failures can set error_terminate before the
    /// workflow reaches the state transition that clears auto_quit.
    while(BOOL_SETTING(auto_quit)
          && not BOOL_SETTING(error_terminate))
    {
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    
    WorkProgress::stop();
    return {};
}

std::string start_converting(std::future<void>& f) {
    if(READ_SETTING(filename, file::Filename).path().empty()) {
        const auto name = settings::choose_output_name();
        SETTING(filename) = file::Filename(name.path().remove_extension());
    }
    
    /// this needs to go first so it gets destroyed last
    /// since we have callbacks in segmenter
    auto bar = cmn::terminal::progress::make_progress_bar({
        .width = 50,
        .postfix = "Converting video..."
    });
    
    std::string last_error;
    Segmenter segmenter(
        [&]() {
            SETTING(terminate) = true;
        },
        [&last_error](std::string error) {
            SETTING(error_terminate) = true;
            SETTING(terminate) = true;
            last_error = error;
        });
    
    /// if we explicitly set -task convert, we want to force the override
    segmenter.start_over().set(true);
    
    Print("Loading source = ",
          no_quotes(utils::ShortenText(READ_SETTING(source, file::PathArray).toStr(), 1000)));
    
    bar.set_progress(0);
    
    ind::ProgressSpinner spinner{
        ind::option::PostfixText{"Recording..."},
        ind::option::ForegroundColor{ind::Color::white},
        ind::option::SpinnerStates{cmn::terminal::progress::spinner_states()},
        ind::option::FontStyles{std::vector<ind::FontStyle>{ind::FontStyle::bold}}
    };
    
    Timer last_tick;
    size_t bar_spinner_index = 0;
    
    if (settings::is_camera_source(READ_SETTING(source, file::PathArray))) {
        segmenter.open_camera();
    } else {
        segmenter.open_video();
    }
    
    auto finite = segmenter.is_finite();
    segmenter.start();
    
    //! get the python init future at this point
    if(f.valid())
        f.get();
    
    segmenter.set_progress_callback([&, video_length = Meta::toStr(segmenter.video_length())](float percent){
        if(std::isnan(percent)
           || std::isinf(percent))
        {
            spinner.tick();
            static std::once_flag flag;
            std::call_once(flag, [](){
                FormatWarning("Percent is infinity.");
            });
            return;
        }
        
        if(percent >= 0) {
            percent = saturate(percent, 0.f, 100.f);
            cmn::terminal::progress::advance_progress_bar_spinner(bar, bar_spinner_index);
            bar.set_progress(percent);
            
            auto frame = segmenter.current_frame();
            bar.set_postfix("Converting "+Meta::toStr(frame)+"/"+video_length+" @ "+dec<1>(segmenter.fps()).toStr()+"fps...");
        } else if(last_tick.elapsed() > cmn::terminal::progress::interval_seconds()) {
            spinner.set_option(ind::option::PostfixText{"Recording ("+Meta::toStr(segmenter.tracker()->frames().end_frame())+")..."});
            spinner.set_option(ind::option::ShowPercentage{false});
            spinner.tick();
            last_tick.reset();
        }
    });
    
    while(not BOOL_SETTING(terminate)
          && not BOOL_SETTING(error_terminate))
        std::this_thread::sleep_for(std::chrono::seconds(1));
    
    if(not BOOL_SETTING(error_terminate)) {
        spinner.set_option(ind::option::ForegroundColor{ind::Color::green});
        spinner.set_option(ind::option::PrefixText{"✔"});
        spinner.set_option(ind::option::ShowSpinner{false});
        spinner.set_option(ind::option::PostfixText{"Done."});
    } else {
        spinner.set_option(ind::option::ForegroundColor{ind::Color::red});
        spinner.set_option(ind::option::PrefixText{"X"});
        spinner.set_option(ind::option::ShowSpinner{false});
        spinner.set_option(ind::option::PostfixText{"Failed."});
    }
    
    if(finite) {
        bar.set_progress(100);
        bar.mark_as_completed();
    } else
        spinner.mark_as_completed();
    
    return last_error;
}

#ifdef TREX_WEB_RUNTIME_SDK
#include <wasm_torch_runtime/runtime.h>
#endif
#ifdef TREX_WEBGPU_SMOKE_TEST
#include <emscripten/emscripten.h>
#endif

int main(int argc, char**argv) {
#ifdef TREX_WEB_RUNTIME_SDK
#ifdef TREX_WEBGPU_SMOKE_TEST
    const auto reject_webgpu_adapter = EM_ASM_INT({
        return new URLSearchParams(location.search).has('webgpu-unavailable');
    });
#else
    constexpr bool reject_webgpu_adapter = false;
#endif
    if(wasm_torch_start_device(reject_webgpu_adapter) != 0)
        Print("Cannot start the browser WebGPU worker. Automatic device selection can use the CPU.");
#endif

    CommandLine::use_utf8_process_arguments(argc, argv);
#ifdef NDEBUG
    cv::utils::logging::setLogLevel(cv::utils::logging::LogLevel::LOG_LEVEL_ERROR);
#endif
    
    using namespace gui;
    init_signals();
#ifdef WIN32
    SetConsoleOutputCP( 65001 );
#endif
#ifdef WIN32
    if (_isatty(_fileno(stdout)))
#else
    if (isatty(fileno(stdout)))
#endif
    {
        
        const int padding = 0;//std::max(0, static_cast<int>(std::max(version.size(), build.size())) + 2 - 13);
        // ASCII rendering of gfx/TRex_256.png.
        std::istringstream logo(R"logo(
         _._
       :**--+#*-. -####+-
     .**.   ..:=##==+%@++=-:.
    +%@*   +@@#  .-*#+=+%@@@@%**+=-.
  :#@@@@#. -##+  .  .-+%@@@@@+ .%@@%-
 =%@%@@@@%+:. .-*%*=::-#@@@@@@##@@@@%.
:@%-=@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@-
.=:+@@@@%=+%@@@@@@@@@@@@@@@@@@@@@@@@@=
  +%-*@@* :+-*%@@@@@@@@@@@@@@@@@@@@@%:
 -#:*@@@* .. =+:=+*####**+++=++=:+-
   +@@@@* -  .. :%:. +*.  *# :%. -
   =@@@@%-*. .  .--+ .=    .
   .%@@@@@#=-#     :=++.:-
    :%@@@@@@%+. =*    :+*=.-:
    +%@@@@@@@@@#=:  :    :*#=.=
     .-*%@@@@@@@@%=== :=  ..=#*.
         :=*%@@@@@@@*=+=  =-.:+%-
             .::.=*@@@@%%#%%@@#-
                   .:=+****+-.
                        --
)logo");
        std::string line;
        while (std::getline(logo, line))
            printf("%*s%s\n", padding, "", console_color<FormatColor::GRAY, FormatterType::UNIX>(line).c_str());
        //printf("%-*s.::.=*@@@@%%%%#%%%%@@#-\n", padding + 13, version.c_str());
        
        std::string version = g_GIT_DESCRIBE_TAG[0] ? g_GIT_DESCRIBE_TAG : "unknown";
        //if (g_GIT_CURRENT_BRANCH[0] && std::string_view(g_GIT_CURRENT_BRANCH) != "main")
        //    version += "_" + std::string(g_GIT_CURRENT_BRANCH);
        const std::string build = g_GIT_SHA1[0] ? std::string(g_GIT_SHA1).substr(0, 8) : "null";
        
        auto parts = utils::split(version, '-');
        NoNLPrint(fmt::gray("  TRex "));
        if(not parts.empty()) {
            if(not parts.front().empty()
               && parts.front().front() == 'v')
            {
                NoNLPrint("v",fmt::green(parts.at(0).substr(1)));
            } else {
                NoNLPrint(fmt::green(parts.at(0)));
            }
        }
        if(parts.size() >= 2) {
            /// only hash?
            NoNLPrint("-", fmt::cyan(parts.at(1)));
        }
        NoNLPrint("-", fmt::yellow(build));
        
        if (g_GIT_CURRENT_BRANCH[0] && std::string_view(g_GIT_CURRENT_BRANCH) != "main")
            NoNLPrint("_",fmt::cyan(g_GIT_CURRENT_BRANCH));
        NoNLPrint("\n\n");
        fflush(stdout);
    }
    file::DataLocation::create();
    GlobalSettings::create();
    buffers::TileBuffers::create();
    default_config::register_default_locations();
#if COMMONS_DISPATCHER_REQUIRE_EXPLICIT_INSTANCE
    static gui::attr::Dispatcher dispatcher;
    gui::SceneManager::install_dispatcher_instance(&dispatcher);
#endif

    GlobalSettings::write([](Configuration& config){
        ::default_config::get(config);
        
        config.values.set_print_by_default(true);
        config.values.set_all_print_values_to(true);
    });
    
    gui::init_errorlog();
    set_thread_name("main");
    
    /**
     * Some settings related to tracking and
     * object detection
     */
    //SETTING(meta_video_scale) = float(1);
    
    DebugHeader("LOADING COMMANDLINE");
    auto wd = GlobalSettings::write_value<NoType>("wd");
    wd.get().set_do_print(true);
    
    CommandLine::init(argc, argv, true);
    
    namespace py = Python;
    auto cwd = wd.value<file::Path>();
    //auto cwd = file::cwd();
    if(cwd.empty())
        cwd = file::Path(default_config::homedir());
    CommandLine::instance().add_setting("wd", cwd.str());
    
    /*GlobalSettings::register_callbacks({"use_closing", "source", "meta_source_path", "filename", "detect_type", "cm_per_pixel", "track_background_subtraction", "gui_interface_scale", "detect_format", "detect_skeleton"}, [](auto key){
        if(key == "use_closing")
            Print("Changed use_closing to ", BOOL_SETTING(use_closing));
        else if(key == "source")
            Print("Changed source to ", READ_SETTING(source, file::PathArray));
        else if(key == "meta_source_path")
            Print("Changed meta_source_path to ", READ_SETTING(meta_source_path, file::PathArray));
        else if(key == "filename")
            Print("Changed filename to ", READ_SETTING(filename, file::Filename).path());
        else if(key == "detect_type")
            Print("Changed detection type to ", SETTING(detect_type));
        else if(key == "detect_format")
            Print("Changed detection format to ", SETTING(detect_format));
        else if(key == "detect_skeleton")
            Print("Changed detection skeleton to ", SETTING(detect_skeleton));
        else if(key == "cm_per_pixel")
            Print("Changerd cm_per_pixel to ", SETTING(cm_per_pixel));
        else if(key == "track_background_subtraction")
            Print("Changed track_background_subtraction to ", SETTING(track_background_subtraction));
    });*/
    
    for(auto a : CommandLine::instance()) {
        if(a.name == "s"
           && a.value)
        {
            CommandLine::instance().add_setting("settings_file", *a.value);
        }
        else if(a.name == "i"
                && a.value)
        {
            CommandLine::instance().add_setting("source", *a.value);
        }
        else if(a.name == "m"
                && a.value)
        {
            CommandLine::instance().add_setting("detect_model", *a.value);
        }
        else if (a.name == "bm"
                 && a.value)
        {
            CommandLine::instance().add_setting("region_model", *a.value);
        }
        else if(a.name == "d"
                && a.value)
        {
            CommandLine::instance().add_setting("output_dir", *a.value);
        }
        else if(a.name == "dim"
                && a.value)
        {
            CommandLine::instance().add_setting("detect_resolution", *a.value);
        }
        else if(a.name == "o"
                && a.value)
        {
            CommandLine::instance().add_setting("filename", *a.value);
        }
        else if(a.name == "p"
                && a.value)
        {
            CommandLine::instance().add_setting("output_prefix", *a.value);
        }
        else if(a.name == "load") {
            wants_to_load = true;
        }
    }
    
    std::future<void> f;
#if !COMMONS_NO_PYTHON
    try {
        //py::init().get();
        //f = py::schedule([](){
            //Print("Python = ", py::get_instance());
            py::configure_runtime(
                GlobalSettings::instance(),
                file::DataLocation::instance_or_throw(),
                Python::get_instance(),
                &buffers::TileBuffers::get(),
                [](auto& name, auto& mat) {
                    tf::imshow(name, mat);
                },
                []() {
                    tf::destroyAllWindows();
                },
                [](const std::string& message) {
                    FormatWarning("[py] ", message);
                    if(not BOOL_SETTING(nowindow))
                        queue_python_runtime_warning(message);
                }
            );
        //});
    } catch(const std::exception& e) {
        FormatError("Cannot initialize python. Please refer to the above error messages prefixed with [py] to estimate the cause of this issue: ", e.what());
        exit(1);
    }
    
#endif
    using namespace track;
    
    //SETTING(app_name) = std::string("TRex");
    //SETTING(meta_real_width) = 1000_F;
    
    std::stringstream ss;
    for(int i=0; i<argc; ++i) {
        if(i > 0)
            ss << " ";
        if(argv[i][0] == '-')
            ss << argv[i];
        else
            ss << "'" << argv[i] << "'";
    }
    SETTING(meta_cmd) = ss.str();
#if WITH_GITSHA1
    SETTING(meta_build) = std::string(g_GIT_SHA1);
#else
    SETTING(meta_build) = std::string("<undefined>");
#endif

    try {
        CommandLine::instance().load_settings();
        const auto requested = READ_SETTING(source, file::PathArray);
        const bool camera = settings::is_camera_source(requested);
        const auto source = camera ? requested : requested.resolve_if();
        if(BOOL_SETTING(nowindow)) {
            if(auto error = settings::video_source_error(source))
                throw InvalidArgumentException(*error);
        }
        if(not camera && source.all_files_are("pv")) {
            if(CommandLine::instance().settings_keys().contains("filename"))
                throw InvalidArgumentException("Cannot supply an output name (-o) when selecting a PV recording (-i).");
            if(READ_SETTING(task, TRexTask) == TRexTask_t::convert)
                throw InvalidArgumentException("Cannot convert a PV recording. Select the original video with -i.");
            if(source.has_single_match("pv")) {
                const auto pv = file::DataLocation::parse("input", source[0]);
                if(not pv.is_regular())
                    throw InvalidArgumentException("Cannot open the specified pv recording ", pv, ".");
            }
        }
    } catch(const std::exception& ex) {
        FormatError("Cannot load command-line settings: ", ex.what());
        return 1;
    }
    
    std::string last_error;
    auto nowindow = BOOL_SETTING(nowindow);
    if(nowindow) {
        try {
            auto task = READ_SETTING(task, TRexTask);
            if(task == TRexTask_t::none)
                task = determineTaskType();
            if(task == TRexTask_t::none)
                throw U_EXCEPTION("Not sure what to do. Please specify a task (-task <name>) or an input file (-i <path>).");

            Print(SETTING(output_dir));

            sprite::Map cmd_options;
            CommandLine::instance().load_settings(cmd_options);

            settings::load(settings::LoadContext{
                .source = READ_SETTING(source, file::PathArray),
                .filename = READ_SETTING(filename, file::Filename).path(),
                .task = task,
                .type = READ_SETTING(detect_type, track::detect::ObjectDetectionType_t),
                .source_map = cmd_options,
                .quiet = false
            });
            Print(SETTING(output_dir));

            /// in terminal we dont want to async a GUI anyway.
            /// also, on windows we might get in trouble here
            /// if GlobalSettings isnt assigned the right instance
            /// yet in python_dll:
            Print("Waiting for python...");
            if(f.valid())
                f.get();

            if(task == TRexTask_t::convert) {
                last_error = start_converting(f);
                
                if(last_error.empty() && BOOL_SETTING(auto_train)) {

                    try {
                        if (f.valid())
                            f.get();

                        Detection::deinit();
#if !COMMONS_NO_PYTHON
                        Accumulation::on_terminate();
#endif
                        WorkProgress::stop();

                    } catch(const std::exception& e) {
                        FormatExcept("Unknown deinit() error, quitting normally anyways. ", e.what());
                    }
                    
                    wants_to_load = true;
                    SETTING(terminate) = false;
                    SETTING(auto_quit) = true;
                    start_tracking(f);
                } else {
                    WorkProgress::stop();
                }
                
            } else if(task == TRexTask_t::track) {
                last_error = start_tracking(f);
            } else if(task == TRexTask_t::rst) {
                save_rst_files();
            } else {
                throw U_EXCEPTION("Unknown task type: ", task);
            }
        } catch(const std::exception& ex) {
            SETTING(error_terminate) = true;
            SETTING(terminate) = true;
            last_error = ex.what();
        }
        
    } else {
        // get the python init future
        launch_gui(f);
    }
    
    try {
        if (f.valid())
            f.get();

        Detection::deinit();
#if !COMMONS_NO_PYTHON
        Accumulation::on_terminate();
        py::deinit();
#endif
    } catch(const std::exception& e) {
        FormatExcept("Unknown deinit() error, quitting normally anyways. ", e.what());
    }
    
    WorkProgress::signal_shutdown();
    
    if(not nowindow) {
        /// possibly throw if something was left here
        SceneManager::getInstance().update_queue();
        if(auto error_str = SceneManager::getInstance().switching_error().read())
        {
            Print("Returning 1 since switching_error was set: ", *error_str);
            return 1;
        }
    }

    if(BOOL_SETTING(error_terminate)) {
        if(not last_error.empty())
            FormatError(last_error.c_str());
        Print("Returning 1 since error_terminate was set: ", last_error);
        return 1;
    }
    
    Print("Returning 0.");
    return 0;
}
