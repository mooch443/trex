#include "Segmenter.h"
#include <file/DataLocation.h>
#include <processing/Background.h>
#include <core/default_config.h>
#include <file/PathArray.h>
#include <tracking/IndividualManager.h>
#include <tracking/Output.h>
#include <python/Detection.h>
#include <python/OverlayedVideo.h>
#include <misc/CommandLine.h>
#include <core/DetectionTypes.h>
#include <core/SettingsPaths.h>
#include <core/SettingsInitializer.h>
#include <python/BackgroundSubtraction.h>
#include <tracking/PPFrame.h>
#include <tracking/Tracker.h>
#include <ui/Export.h>
#include <python/PrecomuptedDetection.h>
#include <python/PipelineRegistry.h>
#include <grabber/misc/PylonCamera.h>

//#define DEBUG_TM_ITEMS

using namespace track::detect;

namespace track {
Timer start_timer;

file::Path average_name() {
    auto path = file::DataLocation::parse("output", "average_" + READ_SETTING(filename, file::Filename).str() + ".png");
    return path;
}

static file::Path raw_movie_path(const file::Path& output_file_path) {
    auto path = GlobalSettings::read([](const Configuration& config) {
        const auto requested = config.at("save_raw_movie_path").value<file::Path>();
        if(requested.empty())
            return file::Path{};
        return file::DataLocation::parse("output", requested, &config);
    });
    if(not path.empty())
        path = path.absolute();
    if(path.empty() || not path.remove_filename().is_folder())
        path = output_file_path;

    return (path.has_extension() ? path.replace_extension("mp4") : path.add_extension("mp4")).absolute();
}

UninterruptableStep::UninterruptableStep(std::string_view name, std::string_view subname, ManagedThread&& thread) {
    tid = REGISTER_THREAD_GROUP((std::string)name);
    ThreadManager::getInstance().addThread(tid, (std::string)subname, std::move(thread));
}

ThreadGroupId GeneratorStep::threadID() const {
    return tid.load();
}
ThreadGroupId UninterruptableStep::threadID() const {
    return tid.load();
}
bool GeneratorStep::valid() const {
    return threadID().valid();
}
bool UninterruptableStep::valid() const {
    return threadID().valid();
}

GeneratorStep::GeneratorStep(std::string_view name, std::string_view subname, ManagedThread&& thread) {
    tid = REGISTER_THREAD_GROUP((std::string)name);
    ThreadManager::getInstance().addThread(tid, (std::string)subname, std::move(thread));
}

Segmenter::Segmenter(std::function<void()> eof_callback, std::function<void(std::string)> error_callback)
    : error_callback(error_callback), eof_callback(eof_callback)
{
    start_timer.reset();
    
    _generating_step = GeneratorStep("Segmenter", "GeneratorT", {
        [this](auto&){ generator_thread(); }
    });
    _writing_step = UninterruptableStep("Segmenter", "Serialize", {
        [this](auto&){ serialize_thread(); }
    });
    _tracking_step = UninterruptableStep("Segmenter", "Tracking", {
        [this](auto&){ tracking_thread(); }
    });
    
    ThreadManager::getInstance().addOnEndCallback(_tracking_step.threadID(), OnEndMethod{
        [this](){
            if (std::unique_lock guard(_mutex_general);
                _output_file != nullptr)
            {
                auto filename = _output_file->filename();
                const auto length = _output_file->length();
                SETTING(video_length) = uint64_t(length.get());
                _output_file->close();
                _written_frames = length > 0_f ? length - 1_f : Frame_t{};
                _output_file = nullptr;
                if(_stopped_successfully) {
                    if(length > 0_f)
                        Print("Conversion stopped. Converted frames were saved to ", filename.add_extension("pv"), ".");
                    else
                        Print("Conversion stopped before any frames were saved.");
                }
                
                try {
                    if(not BOOL_SETTING(auto_no_outputs)) {
                        std::string suffix;
                        auto filename = file::DataLocation::parse("output_settings");
                        if(filename.exists()) {
                            if(not filename.move_to(filename.add_extension("backup"))) {
                                suffix = "new";
                            }
                        }

                        settings::write_config(_output_file.get(), false, suffix);
                    } else {
                        Print("* not writing settings for ", filename, " because auto_no_outputs was enabled.");
                    }
                } catch(const std::exception&e) {
                    FormatWarning("Cannot write settings file: ", e.what());
                }
                
                /// preserve all parameters
                /*sprite::Map parm;
                for(auto &key : GlobalSettings::map().keys())
                    GlobalSettings::map().at(key).get().copy_to(parm);
                    
                ::settings::load(READ_SETTING(source, file::PathArray),
                                 file::Path(output_file_name()),
                                 default_config::TRexTask_t::track,
                                 SETTING(detect_type),
                                 {},
                                 parm);*/
                
                try {
                    auto test = pv::File::Read(filename);
                    test.print_info();
                    
                } catch(...) {
                    // we are not interested in open-errors
                }
                
                
            }
            
        }
    });
}

bool UninterruptableStep::receive(SegmentationData&& item) {
    std::unique_lock guard(mutex);
    if(data)
        return false;
    
    //thread_print("Last registered item: ", item.written_index());
    
    data = std::move(item);
    ThreadManager::getInstance().notify(tid);
    return true;
}

bool GeneratorStep::receive(std::tuple<Frame_t, std::future<SegmentationData>>&& item) {
    std::unique_lock guard(mutex);
    if(items.size() >= MAX_CAPACITY)
        return false;
    
    items.emplace_back(std::move(item));
    ThreadManager::getInstance().notify(tid);
    return true;
}

void UninterruptableStep::terminate() {
    ThreadManager::getInstance().terminateGroup(threadID());
}

void UninterruptableStep::terminate_wait_blocking() {
    while(true) {
        if(std::unique_lock guard(mutex);
           data)
        {
            // keep iterating until we sent it off{
        } else
            break;
        
        std::this_thread::sleep_for(1ms);
    }
    
    terminate();
}

void GeneratorStep::terminate_wait_blocking(UninterruptableStep& next_step) {
    ThreadManager::getInstance().terminateGroup(threadID());
    
    /// while the generator is shutdown already now,
    /// we still need to wait for the tracker and ffmpeg queue to finish
    /// all the queued up items:
    while (true) {
        if (std::unique_lock guard(mutex);
            items.empty() && not data)
        {
            /// we assume here that we are terminating all of the steps
            /// __in_order__ so that there won't be any more items coming
            /// in after we finished our queue!
            break;
            
        }
        else if(not data) {
            try {
                auto item = std::move(items.front());
                items.erase(items.begin());
                
                if(not std::get<1>(item).valid()) {
                    // error state. the future is invalid
                    // HOW DID THIS HAPPEN
                    FormatError("Cannot identify the issue, but frame ", std::get<0>(item), " is invalid after generating it.");
                    return;
                }
                
                data = std::get<1>(item).get();
                //thread_print("Sending ", data.written_index(), " to serialization...");
                
                if(next_step.receive(std::move(data))) {
                    // we passed it on... no need to wait and try again
                    // in the next loop.
                    continue;
                }
            }
            catch (const std::exception& ex) {
                FormatExcept("Exception while feeding tracker: ", ex.what());
            }
            
        } else {
            // try again to send it... since it didnt work last time
            // we want to try again every time.
            ThreadManager::getInstance().notify(tid);
            
            if(next_step.receive(std::move(data))) {
                continue; // no waiting
            }
        }

        // wait a bit...
        std::this_thread::sleep_for(1ms);
    }
    
    for(auto &item : items)
        std::get<1>(item).get();
    items.clear();
}

Segmenter::~Segmenter() {
    auto time = start_timer.elapsed();
    thread_print("Total time for converting: ", time, "s");
    
    if(_undistort_callbacks)
        GlobalSettings::unregister_callbacks(std::move(_undistort_callbacks));

    {
        std::unique_lock guard(_mutex_general);
        _average_terminate_requested = true;
    }

    /// The averaging task captures this and must finish before member teardown begins.
    try {
        stop_average_generator(true);
    } catch(const std::exception& ex) {
        FormatExcept("Generating the average failed during teardown: ", ex.what());
    } catch(...) {
        FormatExcept("Generating the average failed during teardown.");
    }
    
    try {
        if(auto* mgr = detect::try_current_pipeline_manager())
            mgr->set_weight_limit(1);
    } catch(const std::exception& ex) {
        FormatExcept("Detection pipeline failed during teardown: ", ex.what());
    } catch(...) {
        FormatExcept("Detection pipeline failed during teardown.");
    }

    /// 1. step: stop generating new frames
    _generating_step.terminate_wait_blocking(_writing_step);
    _generating_step = {};
    
    /// 2. step: stop writing stuff to file
    _writing_step.terminate_wait_blocking();
    _writing_step = {};
    
    /// 3. step: stop tracking stuff
    _tracking_step.terminate_wait_blocking();
    _tracking_step = {};
    
    {
        std::scoped_lock guard(_mutex_general, _mutex_video, _mutex_tracker);
        _overlayed_video = nullptr;

        if(_tracker && _tracker->frames().end_frame().valid() && (not _output_file || _output_file->length() > 0_f)) {
            const bool auto_no_outputs = BOOL_SETTING(auto_no_outputs);
            const bool auto_quit = BOOL_SETTING(auto_quit);
            const bool auto_train = BOOL_SETTING(auto_train);
            // Tracking and auto-training load the conversion checkpoint on handoff.
            if(not auto_no_outputs || not auto_quit || auto_train) {
                Output::TrackingResults results(_tracker);
                results.save();
            }

            if(auto_quit && not auto_train && not auto_no_outputs) {
                pv::File* video{ nullptr };
                std::shared_ptr<pv::File> _video;
                if (_output_file) {
                    video = _output_file.get();
                }
                else {
                    _video = pv::File::Make(_output_file_path);
                    video = _video.get();
                }

                /// ensure its opened:
                video->header();

                track::export_data(*video, *_tracker, {}, {}, [](float, std::string_view) {
                    //if (int(p * 100) % 10 == 0) {
                    //    Print("Exporting ", int(p * 100), "%...");
                    //}
                });
            } else if(auto_quit && auto_no_outputs) {
                Print("* not exporting data because auto_no_outputs was enabled.");
            }
        }

        _tracker = nullptr;

        _output_file = nullptr;
        //_next_frame_data = {};
        //_progress_data = {};
        _transferred_blobs.clear();
        //_progress_blobs.clear();
        _transferred_current_data = {};
        //SETTING(source) = file::PathArray();
        //SETTING(filename) = file::Path();
        //SETTING(frame_rate) = uint32_t(-1);
    }

#if WITH_FFMPEG
    if (_queue) {
        _queue->terminate() = true;
        _queue->notify();

        if (_ffmpeg_group.valid())
            ThreadManager::getInstance().terminateGroup(_ffmpeg_group);

        _queue = nullptr;
    }
#endif
    
    try {
        Detection::deinit();
        
    } catch(const std::exception& ex) {
        FormatExcept("Exception during deinit: ", ex.what());
    }
    
    _overlayed_video = nullptr;
    
    std::unique_lock vlock(_mutex_general);
    _output_file = nullptr;

    if(_destroy_callback)
        _destroy_callback(_written_frames);
}

void Segmenter::set_destroy_callback(std::function<void(Frame_t)>&& fn) {
    std::unique_lock vlock(_mutex_general);
    if(_destroy_callback)
        throw RuntimeError("Can only add one destroy callback.");
    _destroy_callback = std::move(fn);
}

Size2 Segmenter::size() const {
    std::unique_lock vlock(_mutex_video);
    return _overlayed_video->source()->size();
}

Frame_t Segmenter::video_length() const {
    std::unique_lock vlock(_mutex_video);
    if(not _overlayed_video || not _overlayed_video->source())
        throw U_EXCEPTION("No video was opened.");
    return _overlayed_video->source()->length();
}

bool Segmenter::is_finite() const {
    std::unique_lock vlock(_mutex_video);
    if(not _overlayed_video || not _overlayed_video->source())
        throw U_EXCEPTION("No video was opened.");
    return _overlayed_video->source()->is_finite();
}

file::Path Segmenter::output_file_path() const {
	return _output_file_path;
}

bool Segmenter::is_average_generating() const {
    std::unique_lock guard(average_generator_mutex);
    if(average_generator.valid()) {
        return true;
    }
    return false;
}

Image::Ptr Segmenter::finalize_bg_image(const cv::Mat& bg) {
    const auto meta_encoding = Background::meta_encoding();
    const uint8_t channels = required_storage_channels(meta_encoding);

    cv::Mat input = bg;
    Image::Ptr ptr = Image::Make(_output_size.height, _output_size.width, max(1u, channels));
    _crop_offsets.apply_copy(bg, input);
    
    if(input.cols != _output_size.width
       || input.rows != _output_size.height)
    {
        FormatWarning("Background has wrong format: ", input.cols, "x", input.rows, "x", input.channels(), " vs. ", _output_size.width, "x", _output_size.height, "x", channels);

    } else if(input.channels() != 3) {
        throw InvalidArgumentException("Background images should always be loaded and created as 3-channel images to make it possible to switch between meta_encodings later on. Was given ", input.cols, "x", input.rows, "x", input.channels(), ".");

    } else if(input.channels() == 3) {
        if(meta_encoding == meta_encoding_t::r3g3b2) {
            assert(channels == 1);
            auto tmp = ptr->get();
            convert_to_r3g3b2<3>(input, tmp);
            
        } else if(channels == 1) {
            assert(meta_encoding == meta_encoding_t::gray);
            cv::cvtColor(input, ptr->get(), cv::COLOR_BGR2GRAY);

        } else if(meta_encoding == meta_encoding_t::rgb8) {
            assert(channels == 3);
            input.copyTo(ptr->get());
            
        } else if(meta_encoding == meta_encoding_t::binary) {
            assert(channels == 0);
            /// we do not need to store any data then...
            ptr->set_to(0u);

        } else {
            throw InvalidArgumentException("Invalid meta_encoding: ", meta_encoding, " to convert the background image.");
        }
    }

    return ptr;
}

std::tuple<bool, cv::Mat> Segmenter::get_preliminary_background(Size2 size) {
    constexpr uint8_t average_channels = 3;
    cv::Mat bg = cv::Mat::zeros(_output_size_before_crop.height, _output_size_before_crop.width, CV_8UC3);
    bg.setTo(255);

    bool do_generate_average { BOOL_SETTING(reset_average) };
    if (not average_name().exists()) {
        do_generate_average = true;
    }
    else {
        Print("Loading average from file ",average_name(),"...");
        bg = cv::imread(average_name().str(), cv::IMREAD_COLOR);

        /// External averages are always three-channel so they can be converted
        /// to whichever storage encoding is selected for the PV.
        if (bg.cols == size.width && bg.rows == size.height && bg.channels() == average_channels) {
            Print("Background image is valid ", size, " with RGB channels.");
            
        } else {
            FormatWarning("Background has wrong format: ", bg.cols, "x", bg.rows, "x", bg.channels(), " vs. ", _output_size_before_crop.width, "x", _output_size_before_crop.height, "x", average_channels);
            bg = cv::Mat::zeros(_output_size_before_crop.height, _output_size_before_crop.width, CV_8UC3);
            do_generate_average = true;
        }
    }
    
    return std::make_tuple(do_generate_average, bg);
}

void Segmenter::set_metadata() {
    auto meta_source_path = READ_SETTING(meta_source_path, file::PathArray);
    if(meta_source_path.empty_or_invalid()) {
        meta_source_path = READ_SETTING(source, file::PathArray);
        if(not settings::is_camera_source(meta_source_path))
            meta_source_path = file::DataLocation::parse("input", meta_source_path);
        SETTING(meta_source_path) = meta_source_path;
    }

    auto config = default_config::generate_delta_config(AccessLevelType::LOAD);
    sprite::Map diff;
    for(auto &[key, value] : config.map) {
        value->copy_to(diff);
    }
    default_config::make_ready_for_export(diff);
    meta_source_path = diff.at("meta_source_path").value<file::PathArray>();
    _output_file->set_metadata(std::move(diff));
    
    pv::Header::ConversionRange_t conversion_range;
    auto video_conversion_range = READ_SETTING(video_conversion_range, Range<long_t>);
    if(video_conversion_range.start != -1)
        conversion_range.start = video_conversion_range.start;
    if(video_conversion_range.end != -1)
        conversion_range.end = video_conversion_range.end;
    
    const auto expression = meta_source_path.expression();
    if(expression && (expression->starts_with("PathArray<")
                      || (not expression->empty() && is_in(expression->front(), '[', '\'', '"'))))
        _output_file->set_source(meta_source_path.toStr());
    else
        _output_file->set_source(expression ? std::string(*expression) : meta_source_path.toStr());
    _output_file->set_conversion_range(conversion_range);
}

void Segmenter::callback_after_generating(cv::Mat &bg) {
    const auto encoding = Background::meta_encoding();
    const auto channels = required_storage_channels(encoding);
    
    {
        std::unique_lock guard(_mutex_tracker);
        if(not _tracker)
            _tracker = Tracker::Make(Image::Make(bg), encoding, READ_SETTING(meta_real_width, Float2_t));
        //else
        //    _tracker->set_average(Image::Make(bg));
    }
    
    open_output_file();
    
    {
        std::unique_lock vlock(_mutex_general);
        try {
            _output_file->set_average(bg);
            
        } catch(const std::exception& ex) {
            FormatWarning("Error setting the background image for ", *_output_file, ": ", ex.what());
            if(auto detect_type = READ_SETTING(detect_type, ObjectDetectionType_t);
               detect_type == ObjectDetectionType::background_subtraction)
            {
                throw U_EXCEPTION("Cannot continue in mode ", detect_type," without a background image. Error: ", ex.what(), "");
            } else {
                _output_file->set_average(cv::Mat::zeros(_output_file->size().height, _output_file->size().width, CV_8UC(channels)));
            }
        }
    }
}

void Segmenter::open_output_file() {
    std::unique_lock vlock(_mutex_general);
    
    if(_output_file) {
        FormatWarning("Outputfile already opened when calling open_output_file.");
        return;
    }
    
    auto source_length = video_length();
    auto range = READ_SETTING(video_conversion_range, Range<long_t>);
    if(not source_length.valid())
        source_length = 0_f;
    _video_conversion_range = Range<Frame_t>{
        range.start == -1
            ? 0_f
            : Frame_t(range.start),
        range.end == -1
            ? source_length
            : min(source_length, Frame_t(range.end))
    };
    
    const auto meta_encoding = Background::meta_encoding();
    auto start_over = _start_over.read();
    
    if((not start_over
        || not start_over.value())
       && _output_file_path.add_extension("pv").exists())
    {
        try {
            _output_file = pv::File::Make<pv::FileMode::MODIFY>(_output_file_path, meta_encoding);
            _output_file->print_info();
            auto &r = _output_file->header().conversion_range;
            if(r.start) {
                if(Frame_t(r.start.value()) != _video_conversion_range.start) {
                    throw RuntimeError("We have different video conversion range starts (", r.start," in the pv file and ", _video_conversion_range.start, " in our settings). We will error out here to be safe.");
                }
            }
            
            if(_output_file->length() > 0_f) {
                _output_file->reset_to_frame(_output_file->length());
                _overlayed_video->reset_to_frame(_video_conversion_range.start + _output_file->length());
            } else {
                throw RuntimeError("Cannot resume an empty PV file. Explicitly start over to replace it.");
            }
            
        } catch(...) {
            // Failed resume attempts must not write a new index/header on close
            // or authorize replacing the existing file.
            try {
                if(_output_file)
                    _output_file->DataFormat::close();
                _output_file = nullptr;
            } catch(...) {
                FormatExcept("Cannot close the file properly...");
            }
            throw;
        }
    }
    
    if(not _output_file) {
        if(start_over && start_over.value())
            _output_file = pv::File::Make<pv::FileMode::OVERWRITE | pv::FileMode::WRITE>(_output_file_path, meta_encoding);
        else
            _output_file = pv::File::Make<pv::FileMode::WRITE>(_output_file_path, meta_encoding);
        
        std::unique_lock vlock(_mutex_video);
        _overlayed_video->reset_to_frame(_video_conversion_range.start);
    }
    
    set_metadata();
}

void Segmenter::trigger_average_generator(bool do_generate_average, cv::Mat& bg) {
    // procrastinate on generating the average async because
    // otherwise the GUI stops responding...
    if(do_generate_average) {
        std::unique_lock guard(average_generator_mutex);
        average_generator = std::async(std::launch::async, [this, size = _output_size_before_crop]()
        {
            struct NotifyGuard {
                std::mutex& mutex;
                std::condition_variable& cv;
                NotifyGuard(std::condition_variable& cv, std::mutex& mutex)
                    : mutex(mutex), cv(cv)
                {}
                ~NotifyGuard() noexcept {
                    std::unique_lock guard{mutex};
                    cv.notify_all();
                }
            } guard(average_variable, average_generator_mutex);
            
            /// Keep the external average in full three-channel form. VideoSource
            /// expands inherently grayscale inputs to three equal channels.
            cv::Mat bg = cv::Mat::zeros(size.height, size.width, CV_8UC3);
            bg.setTo(255);
            
            try {
                float last_percent = 0;
                last_percent = 0;
                
                VideoSource tmp(READ_SETTING(source, file::PathArray));
                
                /// Keep the source average in RGB so it remains reusable for
                /// every PV meta encoding.
                tmp.set_colors(ImageMode::RGB);
                tmp.generate_average(bg, 0, [&last_percent, this](float percent) {
                    if(percent > last_percent + 10
                       || percent >= 0.99)
                    {
                        Print("[average] Generating average ", int(percent * 100), "%");
                        last_percent = percent;
                    }
                    _average_percent = percent;
                    
                    return not _average_terminate_requested.load();
                });
                
                if(not _average_terminate_requested) {
                    cv::imwrite(average_name().str(), bg);
                    Print("** generated average ", bg.channels());
                } else {
                    Print("Aborted average image.");
                }
                
            } catch(const std::exception& ex) {
                FormatExcept("Exception when generating the average image: ", ex.what());
            } catch(...) {
                FormatExcept("Unknown exception when generating the average image.");
            }
            
            Image::Ptr ptr;
            cv::Mat mat;
            try {
                ptr = finalize_bg_image(bg);
                mat = ptr->get();
            } catch(const std::exception& ex) {
                FormatExcept("Exception when finalizing the average image: ", ex.what());
            } catch(...) {
                FormatExcept("Unknown exception when finalizing the average image.");
            }
            
            try {
                callback_after_generating(mat);
            } catch(const std::exception& ex) {
                FormatExcept("Exception in callback: ", ex.what());
            } catch(...) {
                FormatExcept("Unknown exception in callback.");
            }

            try {
                if(detection_type() == ObjectDetectionType::background_subtraction)
                    BackgroundSubtraction::set_background(std::move(ptr));
                else if(detection_type() == ObjectDetectionType::precomputed)
                    PrecomputedDetection::set_background(std::move(ptr), Background::meta_encoding());
                else if(detection_type() == ObjectDetectionType::yolo
                        || detection_type() == ObjectDetectionType::sam3)
                    Detection::set_background(ptr);
            } catch(const std::exception& ex) {
                FormatExcept("Exception when setting the background image: ", ex.what());
            } catch(...) {
                FormatExcept("Unknown exception when setting the background image.");
            }
        });
        
        /// if background subtraction is disabled for tracking, we don't need to
        /// wait for the average image to generate first:
        if(not BOOL_SETTING(track_background_subtraction)) {
            const auto encoding = Background::meta_encoding();
            const auto storage_channels = required_storage_channels(encoding);
            
            {
                std::unique_lock guard(_mutex_tracker);
                auto image_size = _output_size_before_crop;
                _tracker = Tracker::Make(Image::Make(image_size.height, image_size.width, storage_channels), encoding, READ_SETTING(meta_real_width, Float2_t));
            }

            open_output_file();
        }
        
    } else {
        Image::Ptr ptr;
        
        try {
            ptr = finalize_bg_image(bg);
        } catch(const std::exception& ex) {
            FormatExcept("Exception when finalizing the average image: ", ex.what());
        } catch(...) {
            FormatExcept("Unknown exception when finalizing the average image.");
        }
        
        try {
			cv::Mat mat = ptr->get();
            callback_after_generating(mat);
            
        } catch(const std::exception& ex) {
            FormatExcept("Exception in callback: ", ex.what());
        } catch(...) {
            FormatExcept("Unknown exception in callback.");
        }

        try {
            if(detection_type() == ObjectDetectionType::background_subtraction)
                BackgroundSubtraction::set_background(Image::Make(*ptr));
            else if(detection_type() == ObjectDetectionType::precomputed)
                PrecomputedDetection::set_background(Image::Make(*ptr), Background::meta_encoding());
            else if(detection_type() == ObjectDetectionType::yolo
                    || detection_type() == ObjectDetectionType::sam3)
                Detection::set_background(Image::Make(*ptr));
            else
                throw RuntimeError("Unknown detection_type of ", detection_type(), " when setting average image.");
        } catch(const std::exception& ex) {
            FormatExcept("Exception when setting the background image: ", ex.what());
        } catch(...) {
            FormatExcept("Unknown exception when setting the background image.");
        }
    }
}

void Segmenter::open_video() {
    const auto source = GlobalSettings::read([this](const Configuration& config) {
        const auto source = file::DataLocation::parse("input", config.at("source").value<file::PathArray>(), &config);
        if(auto error = settings::video_source_error(source))
            throw InvalidArgumentException(*error);
        const auto name = settings::choose_output_name(config);
        _output_file_path = file::DataLocation::parse("output", name.path(), &config).remove_extension();
        return source;
    });
    VideoSource video_base(source);
    video_base.set_colors(ImageMode::RGB);
    const auto video_base_length = video_base.length();
    
    _crop_offsets = READ_SETTING_WITH_DEFAULT(crop_offsets, CropOffsets{});

    if(READ_SETTING(frame_rate, uint32_t) <= 0)
        SETTING(frame_rate) = Settings::frame_rate_t(video_base.framerate() != short(-1) ? video_base.framerate() : 25);
    
    /*if (READ_SETTING(filename, file::Filename).path().empty()) {
        throw U_EXCEPTION("Filename was empty for converting a video.");
        SETTING(filename) = file::DataLocation::parse("output", file::Path(file::Path(video_base.base()).filename()));
    }
    
    _output_file_name = READ_SETTING(filename, file::Filename).path();*/
    
    prefixed_print("convert", "source = ", no_quotes(utils::ShortenText(READ_SETTING(source, file::PathArray).toStr(), 1000)));
    prefixed_print("convert", "output to ", _output_file_path);
    prefixed_print("convert", "video_base = ", video_base.base());
    prefixed_print("convert", "length = ", video_base.length());
    prefixed_print("convert", "frame_rate = ", video_base.framerate());

    setDefaultSettings();
    
    const auto meta_video_scale = READ_SETTING(meta_video_scale, float);
    _output_size_before_crop = (Size2(video_base.size()) * meta_video_scale).map(roundf);
    _output_size = _crop_offsets.toPixels(_output_size_before_crop).size();
    SETTING(meta_video_size) = Size2(video_base.size());
    //SETTING(output_size) = _output_size;
    
    _processor_initializing = true;
    
    {
        std::unique_lock vlock(_mutex_video);
        _overlayed_video = std::unique_ptr<BasicProcessor>(new VideoProcessor{
            Detection{},
            std::move(video_base),
            _should_terminate,
            [this]() {
                /// we generated some SegmentationData!
                _generating_step.notify();
            }
        });
    }
    
    _overlayed_video->source()->set_video_scale(meta_video_scale);
    _overlayed_video->source()->set_crop_offsets( _crop_offsets);

    auto source_length = video_length();
    if(not source_length.valid())
        source_length = video_base_length;
    SETTING(video_length) = uint64_t(source_length.valid() ? source_length.get() : 0u);
    //SETTING(cm_per_pixel) = Settings::cm_per_pixel_t(0.01);
    //SETTING(meta_real_width) = Float2_t(_output_size.width);

    //READ_SETTING(cm_per_pixel) = float(SETTING(meta_real_width, float) / _overlayed_video->source.size().width);

    printDebugInformation();

    auto [do_generate_average, bg] = get_preliminary_background(video_base.size());
    static_assert(ObjectDetection<Detection>);

    _start_time = std::chrono::system_clock::now();
    //_output_file_name = file::DataLocation::parse("output", READ_SETTING(filename, file::Path));
    DebugHeader("Output: ", _output_file_path);
    
    init_undistort_from_settings();

    auto path = _output_file_path.remove_filename();
    if (not path.exists()) {
        path.create_folder();
    }

    trigger_average_generator(do_generate_average, bg);

    open_output_file();
}

void Segmenter::open_camera() {
    const auto source = GlobalSettings::read([this](const Configuration& config) {
        const auto source = config.at("source").value<file::PathArray>();
        const auto name = settings::choose_output_name(config);
        _output_file_path = file::DataLocation::parse("output", name.path(), &config).remove_extension();
        return source;
    });
    const bool use_basler = source.expression() == "basler";
    
    _crop_offsets = READ_SETTING_WITH_DEFAULT(crop_offsets, CropOffsets{});
    
    /// find out which number of channels we are interested in:
    //const auto encoding = Background::meta_encoding();
    //const uint8_t channels = required_image_channels(encoding);

    if(settings::is_camera_source(source)) {
        //if(not CommandLine::instance().settings_keys().contains("detect_model"))
        //    SETTING(detect_model) = file::Path(Yolo::default_model());
        //if(not CommandLine::instance().settings_keys().contains("save_raw_movie"))
        {
        //    SETTING(save_raw_movie) = true;
        }
    }

    setDefaultSettings();
    
    _start_time = std::chrono::system_clock::now();
    DebugHeader("Output: ", _output_file_path);

    /// expecting canonical name here
    auto path = _output_file_path.remove_filename();
    if (not path.exists()) {
        path.create_folder();
    }
    
    auto init_camera_pipeline = [&](auto&& camera) {
        //SETTING(output_size) = _output_size;
        SETTING(meta_video_size) = camera.size();
        
        if(BOOL_SETTING(save_raw_movie)) {
            const auto path = raw_movie_path(output_file_path());
            SETTING(save_raw_movie_path) = path;
            SETTING(meta_source_path) = file::PathArray::from_file(path);
            SETTING(meta_video_scale) = 1.f;
        }
        
        _output_size_before_crop = (Size2(camera.size()) * READ_SETTING(meta_video_scale, float)).map(roundf);
        _output_size = _crop_offsets.toPixels(_output_size_before_crop).size().map(roundf);
        SETTING(video_conversion_range) = Range<long_t>(-1,-1);
        
        auto detect_type = READ_SETTING(detect_type, ObjectDetectionType_t);
        if(std::unique_lock vlock(_mutex_video);
           detect_type == ObjectDetectionType::background_subtraction)
        {
            _overlayed_video = std::make_unique<VideoProcessor<BackgroundSubtraction>>(
               BackgroundSubtraction{},
               std::move(camera),
               _should_terminate,
               [this]() {
                   _generating_step.notify();
                   //_cv_messages.notify_one();
               }
            );
            
        } else if(detect_type == ObjectDetectionType::precomputed) {
            throw InvalidArgumentException("Cannot use precomputed data for camera recordings.");
            
        } else {
            _overlayed_video = std::make_unique<VideoProcessor<Detection>>(
               Detection{},
               std::move(camera),
               _should_terminate,
               [this]() {
                   _generating_step.notify();
                   //_cv_messages.notify_one();
               }
            );
        }
    };

    if(use_basler) {
#if WITH_PYLON
        auto camera_result = fg::PylonCamera::create();
        if(!camera_result) {
            throw InvalidArgumentException(
                "Cannot open Basler camera: " + camera_result.error().user_message
                + "\n" + camera_result.error().diagnostic);
        }
        const auto rate = READ_SETTING(cam_framerate, int);
        SETTING(frame_rate) = Settings::frame_rate_t(rate > 0 ? rate : 25);
        init_camera_pipeline(std::move(*camera_result));
#else
        throw InvalidArgumentException("Basler support is not compiled in this build.");
#endif
    } else {
        fg::Webcam camera;
        camera.set_color_mode(ImageMode::RGB);
        SETTING(frame_rate) = Settings::frame_rate_t(camera.frame_rate() == -1
                                                     ? 25
                                                     : camera.frame_rate());
        init_camera_pipeline(std::move(camera));
    }
    
    _overlayed_video->source()->set_video_scale(READ_SETTING(meta_video_scale, float));
    _overlayed_video->source()->set_crop_offsets( _crop_offsets);
    _overlayed_video->source()->notify();
    
    auto source_length = video_length();
    SETTING(video_length) = uint64_t(source_length.valid() ? source_length.get() : 0u);
    //SETTING(cm_per_pixel) = Settings::cm_per_pixel_t(0.01);
    //SETTING(meta_real_width) = Float2_t(_output_size.width);

    //READ_SETTING(cm_per_pixel) = float(SETTING(meta_real_width, float) / _overlayed_video->source.size().width);

    printDebugInformation();

    /*{
        std::unique_lock guard(_mutex_tracker);
        _tracker = std::make_shared<Tracker>(Image::Make(bg), Background::meta_encoding(), READ_SETTING(meta_real_width, Float2_t));
    }
    static_assert(ObjectDetection<Detection>);*/
    _video_conversion_range = Range<Frame_t>{ 0_f, {} };
    init_undistort_from_settings();
    
    auto [do_generate_average, bg] = get_preliminary_background(_output_size_before_crop);
    static_assert(ObjectDetection<Detection>);
    
    trigger_average_generator(do_generate_average, bg);

    /*{
        std::unique_lock vlock(_mutex_general);
        _output_file = pv::File::Make<pv::FileMode::OVERWRITE | pv::FileMode::WRITE>(_output_file_name, encoding);
        set_metadata();
        _output_file->set_average(bg);
    }*/
}

void Segmenter::init_undistort_from_settings() {
    if(_undistort_callbacks)
        return;
    
    _undistort_callbacks = GlobalSettings::register_callbacks({"cam_undistort", "cam_undistort_vector", "cam_matrix"}, [this](auto){
        if(BOOL_SETTING(cam_undistort)) {
            auto cam_data = READ_SETTING(cam_matrix, std::vector<double>);
            auto undistort_data = READ_SETTING(cam_undistort_vector, std::vector<double>);
            _overlayed_video->source()->set_undistortion(std::move(cam_data), std::move(undistort_data));
        } else {
            _overlayed_video->source()->set_undistortion(std::nullopt, std::nullopt);
        }
    });
}

std::string date_time() {
    time_t rawtime;
    struct tm * timeinfo;
    char buffer[80];
    
    time (&rawtime);
    timeinfo = localtime(&rawtime);
    
    strftime(buffer,sizeof(buffer),"%d-%m-%Y %H:%M:%S",timeinfo);
    std::string str(buffer);
    return str;
}

void Segmenter::start() {
    SETTING(meta_conversion_time) = std::string(date_time());
    {
        std::unique_lock vlock(_mutex_general);
        running_id = _output_file->length();
    }
    
    start_recording_ffmpeg();

    ThreadManager::getInstance().startGroup(_generating_step.threadID());
    ThreadManager::getInstance().startGroup(_writing_step.threadID());
    ThreadManager::getInstance().startGroup(_tracking_step.threadID());
}

void Segmenter::start_recording_ffmpeg() {
#if WITH_FFMPEG
    if(BOOL_SETTING(save_raw_movie)) {
        try {
            const auto path = raw_movie_path(output_file_path());
            SETTING(save_raw_movie_path) = path;
            SETTING(meta_source_path) = file::PathArray::from_file(path);
            SETTING(meta_video_scale) = 1.f;
        
            _queue = std::make_unique<FFMPEGQueue>(true,
                output_size(),//_overlayed_video->source()->size(),
                _overlayed_video->source()->channels() == 1
                ? ImageMode::GRAY
                : ImageMode::RGB,
                path,
                is_finite(),
                is_finite() ? _video_conversion_range.length() : Frame_t{},
                [](Image::Ptr&& image) {
                    image = nullptr; // move image back to buffer
                });
            Print("Encoding mp4 into ",path.str(),"... (size = ", _overlayed_video->source()->size(),")");
            
            _ffmpeg_group = ThreadManager::getInstance().registerGroup("RawMovie");
            ThreadManager::getInstance().addThread(_ffmpeg_group, "FFMPEGQueue", ManagedThread{
                [this](auto&){ _queue->loop(); }
            });
            ThreadManager::getInstance().startGroup(_ffmpeg_group);
            
        } catch(...) {
            if(_ffmpeg_group.valid())
                ThreadManager::getInstance().terminateGroup(_ffmpeg_group);
            throw;
        }
    }
#endif
}

bool GeneratorStep::update(UninterruptableStep& next_step) {
    std::unique_lock guard(mutex);
    if(data) {
        // we have an immediately pushable item
        if(next_step.receive(std::move(data))) {
            // data is empty again. continue below
            assert(not data);
            
        } else if(items.size() >= MAX_CAPACITY) {
            // we are over capacity!
            // we cannot keep accumulating objects...
#if !defined(NDEBUG) && defined(DEBUG_TM_ITEMS)
            thread_print("TM enough items queued up...");
#endif
            return false;
        }
    }
    
    if(not data && not items.empty()) {
        // we dont have an immediately pushable item
        // check the future to see if a new element arrived:
        auto& [frame, future] = items.front();
        
        if (frame.valid()
            && future.valid())
        {
            // so we are still waiting... can only go in order
            // of course, since we are processing chronological order
            // (a freaking movie)
            if(cmn::is_future_ready<1ms>(future))
            {
                // yay we can retrieve the segmentationdata!
                try {
                    data = future.get();
                } catch(const std::exception& ex) {
                    throw std::runtime_error("Object detection failed on frame " + Meta::toStr(frame + 1_f) + ": " + BasicProcessor::shorten_error(ex.what()));
                }
                items.erase(items.begin());
                
                if(next_step.receive(std::move(data))) {
                    // data is empty again.
                    assert(not data);
                }
            }
            
        } else {
            // an invalid item has been detected!
            // (frame was invalid)
#if !defined(NDEBUG) && defined(DEBUG_TM_ITEMS)
            thread_print("TM Invalid future ", std::get<0>(items.front()));
#endif
            items.erase(items.begin());
        }
    }
    
    if(items.size() < MAX_CAPACITY
       || not data)
    {
        ThreadManager::getInstance().notify(tid);
    }
    
    // not over capacity, try to fetch more?
    return true;
}

bool GeneratorStep::has_data() const {
    std::unique_lock guard(mutex);
    return data || not items.empty();
}

bool UninterruptableStep::has_data() const {
    std::unique_lock guard(mutex);
    return data;
}

void Segmenter::generator_thread() {
    //set_thread_name("GeneratorT");
    //std::unique_lock guard(_mutex_general);
    //if (_should_terminate || (_next_frame_data && items.size() >= 10))
    //    return;
    
    /// maybe we have some data ready to be transferred!
    /// check whether it is acceptable to retrieve another one...
    /// if there is something, it will be pushed to writing step.
    try {
        if(not _generating_step.update(_writing_step)) {
            // it tells us we cannot continue to add more data.
            // so we have to skip...
            return;
        }
        
    } catch(const std::exception& ex) {
        error_stop(ex.what());
        return;
    }
    
    // if we land here, we likely pushed something to the writing step.
    // see if we can get some stuff from the generator:
    decltype(_overlayed_video->generate()) result;
    
    {
        std::unique_lock vlock(_mutex_video);
        // get from ApplyProcessor / result is future segmentation data
        // We are in Segmenter::generator_thread
        result = _overlayed_video->generate();
    }
    
    if (not result) {
        error_stop("Conversion failed: " + result.error());
        return;
    }

    if(std::holds_alternative<ReachedEOF_t>(result.value())) {
        try {
            Detection::manager().set_weight_limit(1);
        } catch(const std::exception& ex) {
            error_stop("Object detection failed while finishing conversion: " + BasicProcessor::shorten_error(ex.what()));
            return;
        }

        if (std::unique_lock vlock(_mutex_video);
            _overlayed_video->eof())
        {
            vlock.unlock();
#if !defined(NDEBUG) && defined(DEBUG_TM_ITEMS)
            thread_print("TM EOF");
#endif
            _writing_step.notify();

            /// Reaching the source EOF does not mean that every queued
            /// detection future has completed. Let GeneratorStep consume the
            /// pending results first so that a late pipeline exception is
            /// reported through error_stop instead of being masked as EOF.
            if(_generating_step.has_data()) {
                _generating_step.notify();
                return;
            }
            
            if(std::unique_lock guard(_mutex_general);
               not _should_terminate && _output_file && _output_file->length() == 0_f
               && not _generating_step.has_data()
               && not _writing_step.has_data()
               && not _tracking_step.has_data())
            {
                guard.unlock();
                error_stop("The video ended before any frames could be saved.");
                return;
            }
            
            graceful_end();
            return;
        }
             
        //_overlayed_video->reset(0_f);
#if !defined(NDEBUG) && defined(DEBUG_TM_ITEMS)
        thread_print("TM Premature EOF");
#endif
        error_stop("Conversion failed: The video source stopped returning frames before its end.");
        return;
    }
    auto& frame = std::get<BasicProcessor::FrameResult>(result.value());
    if(auto index = std::get<0>(frame);
       not _overlayed_video
       || not _overlayed_video->source()
       || (index.valid()
           && _overlayed_video->source()->is_finite()
           && index > _video_conversion_range.end))
    {
        _writing_step.notify();
        graceful_end();
    }
    else {
        assert(std::get<1>(frame).valid());
        _last_generated_frame = index;
        _generating_step.receive(std::move(frame));
    }
};

double Segmenter::fps() const {
    return _fps.load();
}

double Segmenter::write_fps() const {
    return _write_fps.load();
}

Frame_t Segmenter::current_frame() const {
    return _current_frame.load();
}

std::shared_ptr<Tracker> Segmenter::tracker() const {
    std::unique_lock guard(_mutex_tracker);
    return _tracker;
}

void Segmenter::perform_tracking(SegmentationData&& progress_data) {
    Timer timer;

    // collect all the blobs we find
    std::unordered_map<pv::bid, const pv::Blob*> progress_bdx;
    std::vector<pv::BlobPtr> progress_blobs;
    //thread_print("Tracking frame ", progress_data.written_index());
    
    PPFrame pp;
    
    if (std::unique_lock guard(_mutex_tracker);
        _tracker != nullptr)
    {
        Tracker::preprocess_frame(pv::Frame(progress_data.frame), pp, nullptr,
                                  _tracker->frames(), *_tracker->background(),
                                  NeedGrid::Need, HistorySplitPolicy::Skip);
        
        progress_blobs.reserve(pp.N_blobs());
        pp.transform_all([&](const pv::Blob& blob){
            progress_blobs.emplace_back(pv::Blob::Make(blob));
            progress_bdx[blob.blob_id()] = progress_blobs.back().get();
            
            auto &b = *progress_blobs.back();
            if(b.last_recount_threshold() == -1) {
                if(_tracker->background())
                    b.recount(SLOW_SETTING(track_threshold), *_tracker->background());
                else
                    b.recount(SLOW_SETTING(track_threshold));
            }
        });
        
        _tracker->add(pp);
        pp.transform_all([&](pv::Blob& blob){
            auto it = progress_bdx.find(blob.blob_id());
            if(it != progress_bdx.end()) {
                if(not blob.pixels()) {
                    if(auto& pixels = progress_bdx.at(blob.blob_id())->pixels();
                       pixels)
                    {
                        blob.set_pixels( *pixels );
                    }
                }
                progress_bdx.erase(it);
                
            } else {
#ifndef NDEBUG
                /// weird should not happen
                FormatWarning("Cannot find bdx ", blob.blob_id(), " in the progress_bdx.");
#endif
            }
        });
        
        /// now find all the deleted ones and insert them back in
        pp.unfinalize();
        for(auto &[bdx, ptr] : progress_bdx) {
            pp.add_regular(pv::Blob::Make(*ptr));
        }
        pp.finalize(cmn::source_location::current());
        
        /*if (pp.index().get() % 100 == 0) {
            Print(track::IndividualManager::num_individuals(), " individuals known in frame ", pp.index());
        }*/
        
        /*for(auto &b : _progress_blobs) {
            if(_tracker->background())
                b->recount(SLOW_SETTING(track_threshold), *_tracker->background());
            else
                b->recount(SLOW_SETTING(track_threshold));
        }*/
    }
    
    auto e = timer.elapsed();
    auto _time = _frame_time.load();
    auto _samples = _frame_time_samples.load();
    
    _frame_time = _time + e;
    _frame_time_samples = _samples + 1;
    
    _fps = (_samples + 1) / (_time + e);
    
#if WITH_FFMPEG
    if (progress_data.image
        && _queue) 
    {
        _queue->add(Image::Make(*progress_data.image));
    }
#endif

    {
        _current_frame = pp.index();
        
        std::unique_lock guard(_mutex_current);
        //thread_print("Replacing GUI current ", current.frame.index()," => ", progress.frame.index());
        if(_transferred_current_data)
            overlayed_video()->source()->move_back(std::move(_transferred_current_data.image));
        _transferred_frame = std::move(pp);
        _transferred_current_data = std::move(progress_data);
        _transferred_blobs = std::move(progress_blobs);
    }

    static Timer last_add;
    static double average{ 0 }, samples{ 0 };
    auto c = last_add.elapsed();
    average += c;
    ++samples;

    static Timer frame_counter;
    static size_t num_frames{ 0 };
    static auto mFPS = LOGGED_MUTEX("mFPS");
    static double FPS{ 0 };

    {
        auto g = LOGGED_LOCK(mFPS);
        num_frames++;

        if (frame_counter.elapsed() > 5) {
            FPS = num_frames / frame_counter.elapsed();
            num_frames = 0;
            AbstractBaseVideoSource::_fps = FPS;
            AbstractBaseVideoSource::_samples = 1;
            frame_counter.reset();
            //if(FPS >= 1)
            //    Print("FPS: ", int(FPS));
        }

    }

    if (samples > 10000) {
        Print("Average time since last frame: ", average / samples * 1000.0, "ms (", c * 1000, "ms)");

        average /= samples;
        samples = 1;
    }
    last_add.reset();
};

void Segmenter::stop_average_generator(bool blocking) {
    if(not blocking) {
        std::unique_lock guard(average_generator_mutex);
        if(average_generator.valid()
            && cmn::is_future_ready(average_generator))
        {
            try {
                average_generator.get();
            } catch(const std::exception& ex) {
                FormatExcept("Average generator: ", ex.what());
            }
        }
        
        return;
    }
    
    Timer timer;
    std::unique_lock guard(average_generator_mutex);
    while(average_generator.valid() 
          && not cmn::is_future_ready<1ms>(average_generator))
    {
        
        if(timer.elapsed() > 30) {
            auto loc = cmn::source_location::current();
            FormatExcept("Dead-lock possible in ", loc.file_name(),":", loc.line(), " with ", timer.elapsed(),"s");
            timer.reset();
        }
        average_variable.wait_for(guard, 10ms);
    }
    
    if(average_generator.valid()) {
        try {
            average_generator.get();
        } catch(const std::exception& ex) {
            FormatExcept("Average generator: ", ex.what());
        }
    }
}

std::optional<SegmentationData> UninterruptableStep::transfer_data() {
    std::unique_lock guard(mutex);
    if(data) {
        ThreadManager::getInstance().notify(tid);
        return std::move(data);
    }
    return std::nullopt;
}

void GeneratorStep::notify() const {
    if(not valid())
        return; // not a valid thread
    ThreadManager::getInstance().notify(threadID());
}
void UninterruptableStep::notify() const {
    if(not valid())
        return; // not a valid thread
    ThreadManager::getInstance().notify(threadID());
}

void Segmenter::serialize_thread() {
    auto maybe_data = _writing_step.transfer_data();
    if(not maybe_data) {
        return; // nothing retrieved
    } else {
        // retrieved something... let previous step know its free!
        _generating_step.notify();
    }
    
    Timer timer;
    
    // we got something - write it to file!
    auto &data = maybe_data.value();
    
    double frame_rate = FAST_SETTING(frame_rate);
    if(frame_rate == 0) {
        frame_rate = static_cast<double>(READ_SETTING(frame_rate, Settings::frame_rate_t));
        if(frame_rate == 0)
            throw InvalidArgumentException("frame_rate should not be zero: ", FAST_SETTING(frame_rate), " vs. ", SETTING(frame_rate));
    }
    assert(frame_rate > 0);
    auto fake = double(running_id.get()) / frame_rate * 1000.0 * 1000.0;
    data.frame.set_timestamp(uint64_t(fake));
    data.frame.set_index(running_id++);
    data.frame.set_source_index(Frame_t(data.image->index()));
    assert(data.frame.source_index() == Frame_t(data.image->index()));

    if (std::unique_lock guard(_mutex_general);
        _output_file)
    {
        try {
            if (not _output_file->is_open()) {
                _output_file->set_start_time(_start_time);
                _output_file->set_resolution(_output_size);
                _output_file->set_offsets(_crop_offsets);
            }
            
            // copy the frame to the file:
            _output_file->add_individual(data.frame);
            _written_frames = data.frame.index();
        }
        catch (const std::exception& ex) {
            // we cannot write to the file for some reason!
            FormatExcept("Exception while writing to file: ", ex.what());
            //_should_terminate = true;
            //return;
            throw;
        }
    }
    
    // update fps
    auto e = timer.elapsed();
    auto _time = _write_time.load() + e;
    auto _samples = _write_time_samples.load() + 1;
    
    _write_time = _time;
    _write_time_samples = _samples;
    
    _write_fps = _samples / _time;
    
    // pass it on...
    while(not _tracking_step.receive(std::move(data))) {
        // retry...
        //ThreadManager::getInstance().notify(_tracking_step.tid);
        std::this_thread::sleep_for(1ms);
    }
}

void Segmenter::tracking_thread() {
    try {
        stop_average_generator(FAST_SETTING(track_background_subtraction));
    } catch(const std::exception& ex) {
        FormatExcept("Generating the average failed: ", ex.what());
        //if(FAST_SETTING(track_background_subtraction))
        {
            //FormatExcept("Cannot continue since a background image is required in this mode.");
            error_stop("Cannot continue since a background image is required in this mode.");
            return;
        }
    }
    
    Frame_t index;
    auto next = _tracking_step.transfer_data();
    if(next.has_value()) {
        // retrieved something... let previous step know its free!
        _writing_step.notify();
        
        SegmentationData data = std::move(next.value());
        
        if(data) {
            index = data.original_index();
            
            if (std::unique_lock vlock(_mutex_video);
                _overlayed_video->source()->is_finite())
            {
                auto L = _overlayed_video->source()->length();

                if (L.valid() && index.valid()) {
                    size_t percent = L.get() > 0
                                        ? float(index.get()) / float(L.get()) * 100
                                        : 0;
                    //Print(C, " / ", L, " => ", percent);
                    static size_t last_progress = 0;
                    if (abs(float(percent) - float(last_progress)) >= 1)
                    {
                        std::unique_lock guard(_mutex_current);
                        //bar.set_progress(percent);
                        if(progress_callback)
                            progress_callback(percent);
                        last_progress = percent;
                    }
                }
            }
            else {
                std::unique_lock guard(_mutex_current);
                if(progress_callback)
                    progress_callback(-1);
            }
            
            try {
                perform_tracking(std::move(data));
            }
            catch (const std::exception& e) {
                FormatExcept("Exception while tracking: ", e.what());
                error_stop(e.what());
                return;
            }
            
            /// we somehow leaked an image...
            if(data.image) {
                FormatWarning("We are leaking an image of frame ", data.original_index(), ": ", *data.image);
                overlayed_video()->source()->move_back(std::move(data.image));
            }
            
        } else {
            error_stop("The next frame data contained no data.");
        }
    }
    
    /// if either
    /// 1. we have no video source anymore
    /// 2. we didnt find data and the source is gone
    /// 3. we have a source, found a frame and are over the length of the
    ///    video, so past the length of it
    /// 4. the video is eof and we have no more queue
    /// we end the conversion.
    /*std::unique_lock vlock(_mutex_video);
    if (not _overlayed_video
        || not _overlayed_video->source()
        || (index.valid()
            && _overlayed_video->source()->is_finite()
            && (index >= _overlayed_video->source()->length()
                || index >= _video_conversion_range.end))
        || (not index.valid()
            && not _tracking_step.has_data()
            && _overlayed_video->eof())
        )
    {
#if !defined(NDEBUG) && defined(DEBUG_TM_ITEMS)
        Print("index=", index, " finite=", _overlayed_video->source()->is_finite(), " L=",_overlayed_video->source()->length(), " EOF=",_overlayed_video->eof());
#endif
        vlock.unlock();
        
        try {
            graceful_end();
        } catch(const std::exception& ex) {
            FormatExcept("Exception while trying to gracefully end: ", ex.what());
        }
    }
    thread_print("Tracking ended.");*/
}

void Segmenter::force_stop() {
    /*Print("[shutdown-trace] Segmenter::force_stop current_frame=", _current_frame.load(),
          " generated=", _last_generated_frame,
          " generator_has_data=", _generating_step.has_data(),
          " writer_has_data=", _writing_step.has_data(),
          " tracker_has_data=", _tracking_step.has_data());*/
    if(not _should_terminate.exchange(true)) {
        if(auto* mgr = detect::try_current_pipeline_manager())
            mgr->close_input();
        _generating_step.notify();
    }
}

Frame_t Segmenter::written_frame() const {
    std::unique_lock g{_mutex_general};
    return _written_frames;
}

void Segmenter::error_stop(std::string_view error) {
    auto message = std::string(error);
    auto callback = std::move(error_callback);
    error_callback = nullptr;
    eof_callback = nullptr;
    graceful_end();

    /// The callback may release the last owner of this Segmenter, so it must
    /// be the final operation that can expose completion to another thread.
    if(callback)
        callback(std::move(message));
}

void Segmenter::graceful_end() {
    {
        std::unique_lock guard(_mutex_general);
        _average_terminate_requested = true;
    }
    
    try {
        stop_average_generator(true);
    } catch(const std::exception& ex) {
        FormatExcept("Generating the average failed with error: ", ex.what());
    }
    
    std::unique_lock guard(_mutex_general);
    _average_terminate_requested = false;
    
    if (eof_callback) {
        _stopped_successfully = _should_terminate;
        eof_callback();
        eof_callback = nullptr;
    }
}

void Segmenter::set_progress_callback(std::function<void (float)> callback) {
    std::unique_lock guard(_mutex_current);
    progress_callback = callback;
}

std::tuple<SegmentationData, track::PPFrame, std::vector<pv::BlobPtr>> Segmenter::grab() {
    std::unique_lock guard(_mutex_current);
    if (_transferred_current_data.image) {
        return {
            std::move(_transferred_current_data),
            std::move(_transferred_frame),
            std::move(_transferred_blobs)
        };
    }
    SegmentationData data;
    data.frame.set_encoding(Background::meta_encoding());
    return {std::move(data), track::PPFrame{}, std::vector<pv::BlobPtr>{}};
}

void Segmenter::reset(Frame_t frame) {
    std::unique_lock vlock(_mutex_video);
    if(not _overlayed_video)
        throw U_EXCEPTION("No overlayed_video set.");
    _overlayed_video->reset_to_frame(frame);
}

void Segmenter::setDefaultSettings() {
    //SETTING(detect_only_classes) = track::detect::PredictionFilter{};
    //READ_SETTING(track_conf_threshold) = SETTING(detect_conf_threshold, Float2_t);
}

void Segmenter::printDebugInformation() {
    DebugHeader("Starting tracking of");
    Print("average at: ", average_name());
    using namespace track::detect;
    if(detection_type() != ObjectDetectionType::sam3) {
        Print("model: ", detect::yolo::current_detect_model_path());
        Print("region model: ", READ_SETTING(region_model, file::Path));
    }
    Print("video: ", no_quotes(utils::ShortenText(READ_SETTING(source, file::PathArray).toStr(), 1000)));
    Print("model resolution: ", READ_SETTING(detect_resolution, DetectResolution));
    Print("output size: ", _output_size);
    Print("output path: ", _output_file_path);
    Print("color encoding: ", READ_SETTING(meta_encoding, meta_encoding_t::Class));
}

std::future<std::optional<std::set<std::string_view>>> Segmenter::video_recovered_error() const {
    return std::async(std::launch::async, [this]() -> std::optional<std::set<std::string_view>> {
        std::unique_lock vlock(_mutex_video);
        if(not _overlayed_video)
            return std::nullopt;
        auto e = _overlayed_video->source()->recovered_errors();
        if(not e.empty()) {
            return e;
        }
        return std::nullopt;
    });
}

}
