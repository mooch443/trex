#pragma once
#include <commons.pc.h>
#include <core/AbstractVideoSource.h>
#include <core/BaslerVideoSource.h>
#include <core/DetectionTypes.h>
#include <core/TileImage.h>
#include <processing/ResizeImage.h>
#include <python/Detection.h>
#include <core/VideoVideoSource.h>
#include <core/WebcamVideoSource.h>


template<typename T>
concept overlay_function = requires {
    requires std::invocable<T, TileImage&&>;
//{ std::invoke_result<T, const Image&>::type } -> std::convertible_to<Image::Ptr>;
};

class BasicProcessor {
    GETTER(std::unique_ptr<AbstractBaseVideoSource>, source);  // Video source
public:
    // Type alias for the result of an asynchronous network call
    using FrameResult = std::tuple<Frame_t, std::future<SegmentationData>>;
    using AsyncResult = VideoResult<FrameResult>;

    /// Keeps the start and tail of long detector and video diagnostics.
    static std::string shorten_error(std::string error_msg) {
        constexpr size_t max_len = 300u;
        if (error_msg.length() > max_len) {
            error_msg = error_msg.substr(0u, max_len / 2u) + "[...]" + error_msg.substr(error_msg.length() - max_len / 2u - 1u);
        }
        return error_msg;
    }

    BasicProcessor() = default;
    BasicProcessor(const BasicProcessor&) = delete;
    BasicProcessor& operator=(const BasicProcessor&) = delete;
    BasicProcessor(BasicProcessor&&) = delete;
    BasicProcessor& operator=(BasicProcessor&&) = delete;

    BasicProcessor(std::unique_ptr<AbstractBaseVideoSource>&& src)
        : _source(std::move(src))
    {}
    
    virtual ~BasicProcessor() = default;
    virtual const track::detect::ModelConfig* model_config() const = 0;
    virtual bool eof() const noexcept = 0;
    virtual void reset_to_frame(Frame_t frame) = 0;
    virtual AsyncResult generate() noexcept = 0;
    virtual double network_fps() noexcept = 0;
};

// Class that represents a video processor. It takes a video source as input
// and applies a function (e.g., machine learning model, background subtraction, etc.)
// to each frame asynchronously.
template<typename F>
    requires track::ObjectDetection<F>
class VideoProcessor : public BasicProcessor {
    F _processor_fn;  // Processing function to apply to each frame
    const std::atomic<bool>& _stop_requested;

    mutable std::mutex _index_mutex;  // Mutex for synchronizing frame index updates
    GETTER_I(Frame_t, current_frame_index, 0_f); // Current frame index

    useMat_t _resized_buffer;  // Buffer for resized image

    // Queue for asynchronous operations
    RepeatedDeferral<std::function<AsyncResult()>> _async_queue;

public:
    // Deleted constructors and assignment operators to prevent copying or moving
    VideoProcessor() = delete;
    VideoProcessor(const VideoProcessor&) = delete;
    VideoProcessor& operator=(const VideoProcessor&) = delete;
    VideoProcessor(VideoProcessor&&) = delete;
    VideoProcessor& operator=(VideoProcessor&&) = delete;
    
    ~VideoProcessor() {
        _async_queue.quit();
        std::scoped_lock guard(_index_mutex);
        _source = nullptr;
    }

    const track::detect::ModelConfig* model_config() const override {
        if constexpr(std::same_as<F, track::Detection>)
            return _processor_fn.model ? &*_processor_fn.model : nullptr;
        return nullptr;
    }

    // Constructor for VideoSource
    template<typename SourceType, typename Callback>
        requires _clean_same<SourceType, VideoSource>
    VideoProcessor(F&& fn, SourceType&& src, const std::atomic<bool>& stop_requested, Callback&& callback)
        : BasicProcessor(std::make_unique<VideoSourceVideoSource>(std::move(src))),
          _processor_fn(std::move(fn)),
          _stop_requested(stop_requested),
          _async_queue(10u, 5u, "ApplyProcessor", [this, callback = std::move(callback)]() {
              return retrieve_and_process_next(callback);
          })
    {
        _async_queue.notify();
    }

    // Constructor for WebcamSource
    template<typename SourceType, typename Callback>
        requires _clean_same<SourceType, fg::Webcam>
    VideoProcessor(F&& fn, SourceType&& src, const std::atomic<bool>& stop_requested, Callback&& callback)
        : BasicProcessor(std::make_unique<WebcamVideoSource>(std::move(src))),
          _processor_fn(std::move(fn)),
          _stop_requested(stop_requested),
          _async_queue(10u, 5u, "ApplyProcessor", [this, callback = std::move(callback)]() {
              return retrieve_and_process_next(callback);
          })
    {
        _async_queue.notify();
    }

    // Constructor for Basler camera source
#if WITH_PYLON
    template<typename SourceType, typename Callback>
        requires _clean_same<SourceType, fg::PylonCamera>
    VideoProcessor(F&& fn, SourceType&& src, const std::atomic<bool>& stop_requested, Callback&& callback)
        : BasicProcessor(std::make_unique<BaslerVideoSource>(std::move(src))),
          _processor_fn(std::move(fn)),
          _stop_requested(stop_requested),
          _async_queue(10u, 5u, "ApplyProcessor", [this, callback = std::move(callback)]() {
              return retrieve_and_process_next(callback);
          })
    {
        _async_queue.notify();
    }
#endif

    // Checks if EOF has been reached for finite video sources
    bool eof() const noexcept override {
        if(_stop_requested)
            return true;
        assert(_source);
        if (not _source->is_finite())
            return false;
        return _source->current_frame_index() >= _source->length();
    }

    // Retrieves and processes the next frame from the video source
    AsyncResult retrieve_and_process_next(const std::function<void()>& callback) {
        std::scoped_lock guard(_index_mutex);
        if(_stop_requested)
            return ReachedEOF_t{};
        Frame_t loaded_frame;
        if(not _source)
            return std::unexpected("Video source is null.");

        try {
            Timer timer_;
            assert(_source);
            
            // get image from resize+cvtColor (last step of video source)
            // => here (ApplyProcessor)
            auto maybe_image = _source->next();
            if(not maybe_image)
                return std::unexpected(shorten_error(std::move(maybe_image.error())));

            if(std::holds_alternative<ReachedEOF_t>(maybe_image.value()))
                return ReachedEOF_t{};
            auto& image = std::get<PreprocessedFrame>(maybe_image.value());
            loaded_frame = image.index + 1_f;
            
#ifndef NDEBUG
            static double average_time = 0, sample_count = 0;
            average_time += timer_.elapsed() * 1000;
            ++sample_count;
            if ((size_t)sample_count % 1000 == 0) {
                Print("Waited for source frame for ", average_time / sample_count, "ms");
                sample_count = 0;
                average_time = 0;
            }
#endif

            useMat_t* current_use{ image.buffer.get() };
            image.ptr->set_index(image.index.get());
            
            // could use image here
            const Size2 source_size(current_use->cols, current_use->rows);
            const auto* model = model_config();
            Size2 detector_size = track::detect::get_model_image_size(model, source_size);
            const uint16_t detect_tile_target_width = READ_SETTING(detect_tile_target_width, uint16_t);
            const size_t detect_tile_image = READ_SETTING(detect_tile_image, uchar);
            const float detect_tile_overlap = READ_SETTING(detect_tile_overlap, float);
            const bool tiling_requested = detect_tile_target_width > 0 || detect_tile_image > 1;

            auto [computed_size, computed_detector] = compute_tiling_dimensions(
                Size2(current_use->cols, current_use->rows),
                detector_size,
                detect_tile_target_width,
                detect_tile_image);
            detector_size = computed_detector;

            TileImage tiled;
            if(not tiling_requested
               && (current_use->cols != computed_size.width || current_use->rows != computed_size.height))
            {
                const auto geometry = cmn::resize_image_into(
                    *current_use,
                    computed_size,
                    _resized_buffer,
                    model && model->requires_exact_input_size
                        ? cmn::ImageResizeMode::stretch
                        : model && model->resize_step ? cmn::ImageResizeMode::fit_long_edge
                                                      : cmn::ImageResizeMode::letterbox,
                    track::detect::DetectResolution::padding_color(model ? model->resize_step : 0));
                current_use = &_resized_buffer;
                tiled = TileImage(*current_use, std::move(image.ptr), detector_size, source_size, detect_tile_overlap);
                tiled.images.front().geometry = {
                    .source_region = track::SourceRect(0, 0, source_size.width, source_size.height),
                    .tile_content = track::TileRect(
                        -geometry.offset.x,
                        -geometry.offset.y,
                        geometry.content_size.width,
                        geometry.content_size.height),
                    .tile_size = detector_size
                };
            } else {
                // In tiled mode, crop tiles directly from the source frame instead of pre-resizing it.
                tiled = TileImage(*current_use, std::move(image.ptr), detector_size, source_size, detect_tile_overlap);
            }
            tiled.callback = callback;
            _source->move_back(std::move(image.buffer));
            
            try {
                auto future = _processor_fn.apply(std::move(tiled));
                if(not future.valid()) {
                    if(_stop_requested)
                        return ReachedEOF_t{};
                    return std::unexpected("Object detection stopped accepting frames.");
                }
                return std::make_tuple(image.index, std::move(future));
            } catch(const std::exception& e) {
                return std::unexpected("Object detection: " + shorten_error(e.what()));
            }
            
        } catch(const std::exception& e) {
            auto context = loaded_frame.valid()
                ? "Could not prepare frame " + Meta::toStr(loaded_frame) + " from "
                : "Could not read ";
            return std::unexpected(context + Meta::toStr(*_source) + ": " + shorten_error(e.what()));
        }
    }

    // Resets the video source to a specified frame
    void reset_to_frame(Frame_t frame) override {
        std::scoped_lock guard(_index_mutex);
        _current_frame_index = frame;
        assert(_source);
        if (_source->is_finite())
            _source->set_frame(_current_frame_index);
    }

    // Generates the next frame and applies the processing function on it
    AsyncResult generate() noexcept override {
        //if (eof())
        //    return std::unexpected("End of file reached.");
        return _async_queue.next();
    }

    // Returns the FPS of the video source
    double network_fps() noexcept override {
        return F::fps();
    }
};
