#include "DetectionPreview.h"

#include <core/SettingsPaths.h>
#include <core/TileBuffers.h>
#include <file/DataLocation.h>
#include <misc/CropOffsets.h>
#include <misc/ProtectedProperty.h>
#include <processing/Background.h>
#include <processing/ResizeImage.h>
#include <python/BackendRegistry.h>
#include <python/BackgroundSubtraction.h>
#include <python/PipelineRegistry.h>
#include <python/PythonWrapper.h>
#include <python/SAM3Preview.h>
#include <video/AveragingAccumulator.h>
#include <video/VideoSource.h>
#include <misc/ranges.h>

namespace track {

using namespace detect;

namespace {

// Settings that trigger a preview model reload. Both backends read the
// confidence threshold for each prediction.
struct ModelKey {
    ObjectDetectionType::Class type;
    file::Path model, region;
    DetectResolution resolution;
    default_config::detect_rfdetr_resize_mode_t::Class resize_mode;
    bool force_fp32, optimize, tracking, region_tracking;
    // YOLO selects end-to-end inference or NMS at load time. The numeric IoU is live.
    bool yolo_iou_override;
    std::shared_ptr<const file::PathArray> tracking_source;

    bool operator==(const ModelKey&) const = default;
};

// The reference can be reused while its source, sampling settings and pixel
// layout match. Changing detect_threshold only affects foreground extraction.
struct BackgroundKey {
    std::shared_ptr<const file::PathArray> source;
    cv::Size scaled_size;
    cv::Rect crop;
    meta_encoding_t::Class encoding;
    file::Path saved_average;
    averaging_method_t::Class method;
    uint32_t samples;
    cmn::Range<long_t> range;

    bool operator==(const BackgroundKey&) const = default;
};

} // namespace

struct DetectionPreview::Data {
    // Each selection gets a fresh pointer, even when the same path is selected
    // again. In-flight work checks that identity before using its result.
    ProtectedProperty<std::shared_ptr<const file::PathArray>> source;
    std::atomic_bool closed{false}, used{false};

    // Preview operations serialize access to the backends. Python builds share the worker with the settings model probe.
    std::optional<ModelKey> model;
    std::vector<ModelConfig> configs;
    std::optional<BackgroundKey> background;
    Size2 tile_buffer_size;
    GuardedProperty<std::string> last_error;

#if COMMONS_NO_PYTHON
    std::mutex preview_mutex;
#endif
    void run(auto&& task) {
#if COMMONS_NO_PYTHON
        std::lock_guard guard(preview_mutex);
        task();
#else
        Python::schedule(std::forward<decltype(task)>(task)).get();
#endif
    }

    ~Data() {
        try {
            close();
        } catch(const std::exception& ex) {
            FormatWarning("Could not close the preview detector: ", ex.what());
        }
    }

    void close() {
        if(not closed.exchange(true) && used) {
            run([this] {
                unload();
                if(not tile_buffer_size.empty())
                    buffers::TileBuffers::clear();
            });
        }
    }

    void unload() {
        if(background) {
            if(auto* manager = try_pipeline_manager(ObjectDetectionType::background_subtraction))
                manager->clean_up();

            BackgroundSubtraction::deinit();
            background.reset();
        }

        if(model) {
            if(model->type == ObjectDetectionType::sam3)
                sam3::is_preview() = false;
            backend(model->type)->deinit();
            model.reset();
            configs.clear();
        }
    }

    // TileImage checks out buffers by their final tile size. A preview can
    // change that size while the same source and detector are still active.
    void set_tile_buffer_size(Size2 size) {
        if(tile_buffer_size != size) {
            buffers::TileBuffers::get().set_image_size(size);
            tile_buffer_size = size;
        }
    }

    TileImage prepare_tile(const cv::Mat& pixels, Frame_t index, Size2 detector_size, bool exact, uint16_t resize_step);

    SegmentationData predict(const std::shared_ptr<const file::PathArray>& path,
                             ObjectDetectionType::Class type,
                             ObjectDetectionFormat_t & format,
                             Frame_t index,
                             const cv::Mat& pixels)
    {
        const bool yolo = type == ObjectDetectionType::yolo;
        auto resolution = READ_SETTING(detect_resolution, DetectResolution);
        const bool tracking = yolo && BOOL_SETTING(yolo_tracking_enabled);
        const bool region_tracking = yolo && BOOL_SETTING(yolo_region_tracking_enabled);

        const ModelKey key{
            .type = type,
            .model = yolo
                ? detect::yolo::current_detect_model_path()
                : READ_SETTING(detect_sam3_model, std::optional<file::Path>).value_or(file::Path{}),
            .region = yolo ? detect::yolo::current_region_model_path() : file::Path{},
            .resolution = resolution,
            .resize_mode = yolo
                ? READ_SETTING(detect_rfdetr_resize_mode, default_config::detect_rfdetr_resize_mode_t::Class)
                : default_config::detect_rfdetr_resize_mode_t::automatic,
            .force_fp32 = yolo && BOOL_SETTING(detect_rfdetr_force_fp32),
            .optimize = yolo && BOOL_SETTING(detect_try_optimize_model),
            .tracking = tracking,
            .region_tracking = region_tracking,
            .yolo_iou_override = yolo && READ_SETTING(detect_iou_threshold, std::optional<Float2_t>).has_value(),
            .tracking_source = (not yolo || tracking || region_tracking) ? path : nullptr
        };

        const auto* hooks = ensure_backend(type);
        if(not hooks || not hooks->init || not hooks->apply || not hooks->deinit)
            throw U_EXCEPTION("Preview backend unavailable for ", type, ".");

        if(model != key) {
            unload();
            if(yolo && not detect::yolo::valid_model(key.model))
                return {};

            model = key;
            try {
                if(type == ObjectDetectionType::sam3)
                    sam3::is_preview() = true;
                configs = hooks->init();
            } catch(...) {
                unload();
                throw;
            }
        }

        bool exact = false, region = false;
        uint16_t resize_step = 0;
        for(const auto& config : configs) {
            if(config.task == ModelTaskType::detect) {
                resolution = config.trained_resolution;
                exact = config.requires_exact_input_size;
                resize_step = config.resize_step;
                format = config.output_format;
            } else if(config.task == ModelTaskType::region)
                region = true;
        }

        Size2 size;
        if(resize_step) {
            size = resolution.padded_size(Size2(pixels), resize_step);
        } else if(exact) {
            size = Size2(resolution.width, resolution.height);
        } else if(region) {
            size = Size2(pixels);
        } else {
            const float ratio = float(pixels.rows) / pixels.cols;
            size = Size2(resolution.width, roundf(ratio * resolution.height));
        }

        auto tile = prepare_tile(pixels, index, size, exact, resize_step);

        // The batch hook delivers each frame's postprocessed result through its
        // tile promise. A preview submits one frame and waits for its mask.
        tile.promise = std::make_unique<std::promise<SegmentationData>>();
        auto result = tile.promise->get_future();

        {
            std::vector<TileImage> batch;
            batch.emplace_back(std::move(tile));
            hooks->apply(std::move(batch));
        }

        return result.get();
    }

    SegmentationData subtract(const std::shared_ptr<const file::PathArray>& path,
                              Frame_t index, const cv::Mat& frame, const cv::Mat& pixels,
                              cv::Size scaled, cv::Rect crop)
    {
        const BackgroundKey key{
            .source = path,
            .scaled_size = scaled,
            .crop = crop,
            .encoding = Background::meta_encoding(),
            .saved_average = BOOL_SETTING(reset_average)
                ? file::Path{}
                : file::DataLocation::parse("output", "average_" + READ_SETTING(filename, file::Filename).str() + ".png"),
            .method = READ_SETTING(averaging_method, averaging_method_t::Class),
            .samples = READ_SETTING(average_samples, uint32_t),
            .range = READ_SETTING(video_conversion_range, Range<long_t>)
        };

        if(background != key) {
            unload();

            cv::Mat average;
            if(not key.saved_average.empty() && key.saved_average.is_regular())
                average = cv::imread(key.saved_average.str(), cv::IMREAD_COLOR);

            if(average.size() != frame.size()) {
                if(settings::is_camera_source(*path)) {
                    // The open adapter owns the camera. Use its current frame as
                    // the reference when there is no usable saved average.
                    frame.copyTo(average);

                } else if(path->has_single_match("pv")) {
                    auto video = pv::File::Read((*path)[0]);
                    video.header();
                    video.average().copyTo(average);

                } else {
                    frame.copyTo(average);
                    VideoSource video(*path);
                    video.set_colors(ImageMode::RGB);
                    video.generate_average(average, 0, [&](float) {
                        return not closed && source.get() == path;
                    });
                }
            }

            if(closed || source.get() != path)
                return {};

            if(average.channels() == 4)
                cv::cvtColor(average, average, cv::COLOR_BGRA2BGR);
            else if(average.channels() == 1)
                cv::cvtColor(average, average, cv::COLOR_GRAY2BGR);

            if(average.size() != scaled)
                cv::resize(average, average, scaled);

            cv::Mat encoded = average(crop).clone();
            if(key.encoding == meta_encoding_t::r3g3b2) {
                cv::Mat packed;
                convert_to_r3g3b2<3>(encoded, packed);
                encoded = std::move(packed);
            } else if(key.encoding == meta_encoding_t::gray)
                cv::cvtColor(encoded, encoded, cv::COLOR_BGR2GRAY);
            else if(key.encoding == meta_encoding_t::binary)
                encoded = cv::Mat::zeros(crop.size(), CV_8UC1);

            background = key;
            try {
                BackgroundSubtraction{Image::Make(encoded)};
            } catch(...) {
                unload();
                throw;
            }
        }

        const Size2 size(pixels);
        set_tile_buffer_size(size);

        TileImage tile(pixels, Image::Make(pixels, index.get()), size, size);
        return BackgroundSubtraction::apply(std::move(tile)).get();
    }
};

// Detector results use cropped-frame coordinates. When resizing a single tile,
// record the content rectangle so postprocessing can map through letterbox padding.
TileImage DetectionPreview::Data::prepare_tile(const cv::Mat& pixels, Frame_t index,
                                               Size2 detector_size, bool exact, uint16_t resize_step)
{
    const Size2 size(pixels);
    auto source = Image::Make(pixels, index.get());

    const auto width = READ_SETTING(detect_tile_target_width, uint16_t);
    const auto count = READ_SETTING(detect_tile_image, uchar);
    const auto overlap = READ_SETTING(detect_tile_overlap, float);
    const auto tile_size = compute_tiling_dimensions(size, detector_size, width, count).second;

    set_tile_buffer_size(tile_size);

    if(width > 0 || count > 1 || tile_size == size)
        return TileImage(pixels, std::move(source), tile_size, size, overlap);

    cv::Mat resized;
    const auto geometry = resize_image_into(
        pixels, tile_size, resized,
        exact ? ImageResizeMode::stretch
              : resize_step ? ImageResizeMode::fit_long_edge : ImageResizeMode::letterbox,
        DetectResolution::padding_color(resize_step)
    );

    TileImage tile(resized, std::move(source), tile_size, size);
    tile.images.front().geometry = {
        .source_region = SourceRect(0, 0, size.width, size.height),
        .tile_content = TileRect(
            -geometry.offset.x, -geometry.offset.y,
            geometry.content_size.width, geometry.content_size.height
        ),
        .tile_size = tile_size
    };

    return tile;
}

DetectionPreview::DetectionPreview(const file::PathArray& source) {
    static std::weak_ptr<Data> current;

    _data = current.lock();
    if(not _data || _data->closed) {
        _data = std::make_shared<Data>();
        current = _data;
    }

    if(not source.empty_or_invalid()) {
        _input = settings::is_camera_source(source)
            ? source
            : file::DataLocation::parse("input", source);
    }
}

void DetectionPreview::set_source(const file::PathArray& path) {
    _data->source.set(path.empty_or_invalid()
        ? nullptr
        : std::make_shared<const file::PathArray>(path));
}

void DetectionPreview::release_yolo() {
    if(_data->model && _data->model->type == ObjectDetectionType::yolo)
        _data->unload();
}

void DetectionPreview::close() {
    _data->close();
}

std::optional<DetectionPreview::Result> DetectionPreview::preprocess(Frame_t index, const cv::Mat& frame) const {
    const auto path = _data->source.get();
    if(not path || *path != _input || _data->closed || not index.valid() || frame.empty())
        return std::nullopt;

    if(frame.dims != 2 || frame.depth() != CV_8U || not is_in(frame.channels(), 1, 3, 4))
        return std::nullopt;

    const auto type = detection_type();
    if(type != ObjectDetectionType::background_subtraction
       && type != ObjectDetectionType::yolo
       && type != ObjectDetectionType::sam3)
    {
        return std::nullopt;
    }

    try {
        std::optional<Result> result;

        _data->run([&] -> void {
            // Once the worker starts, close() must wait for it before releasing any backend.
            _data->used = true;
            if(_data->closed || _data->source.get() != path || detection_type() != type)
                return;

            const auto scale = READ_SETTING(meta_video_scale, float);
            const double width = std::trunc(frame.cols * scale);
            const double height = std::trunc(frame.rows * scale);
            if(not std::isfinite(scale) || width < 1 || height < 1
               || width * height > std::numeric_limits<int>::max())
            {
                return;
            }

            cv::Mat scaled = frame;
            if(scale != 1.f)
                cv::resize(frame, scaled, cv::Size(int(width), int(height)));

            cv::Rect roi = READ_SETTING(crop_offsets, CropOffsets).toPixels(Size2(scaled));
            roi &= cv::Rect({}, scaled.size());
            if(roi.empty())
                return;

            const bool subtract = type == ObjectDetectionType::background_subtraction;
            auto pixels = scaled(roi);
            if(pixels.channels() == 1)
                cv::cvtColor(pixels, pixels, subtract ? cv::COLOR_GRAY2BGRA : cv::COLOR_GRAY2BGR);
            else if(subtract && pixels.channels() == 3)
                cv::cvtColor(pixels, pixels, cv::COLOR_BGR2BGRA);
            else if(not subtract && pixels.channels() == 4)
                cv::cvtColor(pixels, pixels, cv::COLOR_BGRA2BGR);

            if(not pixels.isContinuous())
                pixels = pixels.clone();

            ObjectDetectionFormat_t format = type == ObjectDetectionType::yolo
                ? ObjectDetectionFormat::none
                : ObjectDetectionFormat::masks;

            auto detections = subtract
                ? _data->subtract(path, index, frame, pixels, scaled.size(), roi)
                : _data->predict(path, *type, format, index, pixels);


            result = Result{
                .scaled_size = scaled.size(),
                .crop = roi,
                .format = format,
                .type = type,
                .detections = std::move(detections)
            };

            if(not result->detections
               || _data->closed
               || _data->source.get() != path
               || detection_type() != type)
            {
                result.reset();
            }
        });

        _data->last_error.set({});

        return result;

    } catch(const std::exception& ex) {
        if(_data->last_error.set(ex.what()))
            FormatWarning("Detection preview: ", ex.what());
    }

    return std::nullopt;
}

glz::generic DetectionPreview::object_json(const Result& result) const {
    // The in-memory masks can outnumber the 16-bit PV object count.
    const auto& masks = result.detections.frame.mask();
    glz::generic::array_t objects;
    objects.reserve(masks.size());
    for(const auto& object : masks) {
        const auto box = lines_dimensions(*object);
        objects.push_back(glz::generic::array_t{
            glz::generic(box.x), glz::generic(box.y),
            glz::generic(box.width), glz::generic(box.height)
        });
    }

    glz::generic json;
    json["objects"] = std::move(objects);

    return json;
}

void DetectionPreview::colorize(const Result& result, cv::Mat& frame) const {
    if(frame.empty() || result.crop.empty())
        return;

    // Project the crop back into the full scaled frame before resizing to the
    // display. The settings may already describe the next frame.
    cv::Mat mask = cv::Mat::zeros(result.scaled_size, CV_8UC1);
    auto cropped = mask(result.crop);
    if(result.type != ObjectDetectionType::background_subtraction
       && result.format != ObjectDetectionFormat::masks)
    {
        for(const auto& object : result.detections.frame.mask()) {
            cv::rectangle(cropped, lines_dimensions(*object), gui::White, 3);
        }
    } else {
        for(const auto& object : result.detections.frame.mask()) {
            for(const auto& line : *object)
                cropped.row(line.y).colRange(line.x0, int(line.x1) + 1).setTo(255);
        }
    }

    if(mask.size() != frame.size())
        cv::resize(mask, mask, frame.size(), 0, 0, cv::INTER_NEAREST);

    if(frame.channels() == 1)
        cv::cvtColor(frame, frame, cv::COLOR_GRAY2BGRA);

    frame.setTo(cv::Scalar(225, 60, 60, 255), mask);
}

}
