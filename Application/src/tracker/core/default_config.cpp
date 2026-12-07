#include "default_config.h"
#include <file/PathArray.h>
#include <video/AveragingAccumulator.h>
#include <misc/SpriteMap.h>
#include <misc/Path.h>
#include <core/SizeFilters.h>
#include <core/idx_t.h>
#include "GitSHA1.h"
#include <misc/bid.h>
#include <misc/colors.h>
#include <core/DetectionTypes.h>
#include <core/SettingsPaths.h>
#include <core/Border.h>
#include <core/TrackingSettings.h>
#include <pv.h>
#include <misc/CropOffsets.h>
#include <core/GPURecognitionTypes.h>
#include <core/DetectAnnotation.h>
#include <core/FrameTags.h>
#include <core/FOI.h>
#include <core/TrackingSettings.h>

#ifndef WIN32
#include <unistd.h>
#include <sys/types.h>
#include <pwd.h>
#endif

#include <misc/default_settings.h>
#include <file/DataLocation.h>
#include <misc/zipper.h>


#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <string>
#include <limits.h>
#endif

const auto homedir = []() {
#ifndef WIN32
    struct passwd* pw = getpwuid(getuid());
    const char* homedir = pw->pw_dir;
    return std::string(homedir);
#else
    char* home;
    size_t size;
    if (_dupenv_s(&home, &size, "USERPROFILE"))
        return std::string();
    auto str = std::string(home);
    free(home);
    return str;
#endif
}();

#include <misc/default_settings.h>

using namespace cmn::file;
#define CONFIG adding.add<ParameterCategoryType::CONVERTING>

namespace track::detect {

ENUM_CLASS_DOCS(ObjectDetectionType,
"Disable object detection.",
"Detect objects using the machine-learning model selected by `detect_model`.",
"Segment objects using SAM3 and prompts from `detect_sam3_prompt`, with an optional checkpoint override in `detect_sam3_model`.",
"Detect foreground objects by comparing video frames with a background image.",
"Load existing detections from the CSV selected by `detect_precomputed_file`."
)

ENUM_CLASS_DOCS(ObjectDetectionFormat,
"No detection output format specified.",
"Axis-aligned bounding boxes around detected objects.",
"Pixel masks describing detected objects.",
"Object poses represented by keypoints.",
"Oriented bounding boxes around detected objects.",
"Point locations of detected objects."
)

}

namespace cmn {

/// ENUM_CLASS(meta_encoding_t, gray, r3g3b2, rgb8, binary);
ENUM_CLASS_DOCS(meta_encoding_t,
                "Grayscale video, calculated by simply extracting one channel (default R) from the video.",
                "Encode all colors into a 256-colors unsigned 8-bit integer. The top 2 bits are blue (4 shades), the following 3 bits green (8 shades) and the last 3 bits red (8 shades).",
                "Encode all colors into a full color 8-bit R8G8B8 array.",
                "Pixels are either 0 or 1, no shades or colors in between.");

}

namespace default_config {

const std::string& homedir() {
    return ::homedir;
}

ENUM_CLASS_DOCS(individual_image_normalization_t,
                "No normalization. Images will only be cropped out and used as-is.",
                "Images will be cropped out and aligned as in idtracker.ai using the main axis calculated using `image moments`.",
                "Images will be cropped out and rotated so that the head will be fixed in one position and only the tail moves.",
                "Images will be aligned parallel to the x axis."
)

ENUM_CLASS_DOCS(heatmap_normalization_t,
                "No normalization at all. Values will only be averaged per cell.",
                "Normalization based in value-space. The average of each cell will be divided by the maximum value encountered.",
                "The cell sum will be divided by the maximum cell value encountered.",
                "Displays the variation within each cell."
)

ENUM_CLASS_DOCS(gui_recording_format_t,
    "AVI / video format (codec MJPG is used)",
    "MP4 / video format (codec H264 is used)",
    "individual images in JPEG format",
    "individual images in PNG format"
)

ENUM_CLASS_DOCS(peak_mode_t,
    "The head is broader than the tail.",
    "The tail is broader than the head."
)

ENUM_CLASS_DOCS(matching_mode_t,
    "Maximizes the probability sum by assigning (or potentially not assigning) individuals to objects in the frame. This returns the correct solution, but might take long for high quantities of individuals.",
    "Simply assigns the highest probability edges (blob to individual) to all individuals - first come, first serve. Parameters have to be set very strictly (especially speed) in order to have as few objects to choose from as possible and limit the error.",
    "The hungarian algorithm (as implemented in O(n^3) by Mattias Andrée `https://github.com/maandree/hungarian-algorithm-n3`).",
    "Runs all algorithms and pits them against each other, outputting statistics every few frames.",
    "Uses automatic selection based on density.",
    "No algorithm, direct assignment."
)

ENUM_CLASS_DOCS(output_format_t,
    "A standard data format, comma-separated columns for each data stream. Use `output_csv_decimals` to adjust the maximum precision for exported data.",
    "NPZ is basically a collection of binary arrays, readable by NumPy and other plugins (there are plugins available for Matlab and R)."
)

ENUM_CLASS_DOCS(output_invalid_t,
    "Infinity (e.g. np.inf)",
    "NaN (e.g. np.nan)"
)

ENUM_CLASS_DOCS(gpu_verbosity_t,
    "No output during training.",
    "An animated bar with detailed information about the training progress.",
    "One line per epoch."
)

ENUM_CLASS_DOCS(detect_pose_bbx_t,
    "Use model-provided bounding-box overlap for pose tile duplicate matching.",
    "Require model-box overlap plus normalized common-joint distance for pose tile duplicate matching."
)

ENUM_CLASS_DOCS(app_update_check_t,
    "No status has been set yet and the program will ask the user.",
    "Manually check for updates, do not automatically check for them online.",
    "Automatically check for updates periodically (once per week)."
)

ENUM_CLASS_DOCS(blob_split_algorithm_t,
    "Adaptively increase the threshold of closeby objects, until separation.",
    "Same as threshold, but use heuristics to produce results faster. These results might not be as deterministic as with threshold, but usually only differ by 1 or 2 in found threshold value. It is guaranteed, however, that a solution is found if one exists.",
    "Use the previously known positions of objects to place a seed within the overlapped objects and perform a watershed run.",
    "Do not actually attempt to split blobs. Just ignore blobs until they split by themselves."
)

// current, v200, v119, v118_3, v110, v100, convnext_base, vgg_16, vgg_19, mobilenet_v3_small, mobilenet_v3_large, inception_v3, resnet_50_v2, efficientnet_b0, resnet_18
ENUM_CLASS_DOCS(visual_identification_version_t,
    "This always points to the current version.",
    "The v200 model introduces a deeper architecture with five convolutional layers, compared to the four layers in v119. The convolutional layers in v200 have channel sizes of 64, 128, 256, 512, and 512, whereas v119 has channel sizes of 256, 128, 32, and 128. Additionally, v200 incorporates global average pooling and larger dropout rates, enhancing regularization. Both models use Batch Normalization, ReLU activations, and MaxPooling, but v200 features a more complex fully connected layer structure with an additional dropout layer before the final classification.",
    "The v119 model introduces an additional convolutional layer, increasing the total to four layers with channel sizes of 256, 128, 32, and 128, compared to the three layers in v118_3 with channel sizes of 16, 64, and 100. Additionally, v119 features larger fully connected layers with 1024 units in the first layer, whereas v118_3 has 100 units. Both models maintain the use of MaxPooling, Dropout, Batch Normalization, and a final Softmax activation for class probabilities.",
    "The order of Max-Pooling layers was changed, along with some other minor changes.",
    "Changed activation order, added BatchNormalization. No Flattening to maintain spatial context.",
    "The original layout.",
    "The ConvNeXtBase architecture is a deep convolutional neural network (CNN) designed for image classification tasks, featuring a modernized ResNet-inspired structure with large kernel sizes, efficient attention mechanisms, and an optimized design for both computational efficiency and performance, aimed at achieving state-of-the-art results on large-scale image datasets.",
    "The VGG16 architecture is a deep convolutional neural network (CNN) designed for image classification tasks, featuring a simple and straightforward structure with small kernel sizes, a large number of layers, and a focus on simplicity and ease of use, aimed at achieving strong results on small-scale image datasets.",
    "The VGG19 architecture is a deep convolutional neural network (CNN) designed for image classification tasks, featuring a simple and straightforward structure with small kernel sizes, a large number of layers, and a focus on simplicity and ease of use, aimed at achieving strong results on small-scale image datasets.",
    "The MobileNetV3Small architecture is a deep convolutional neural network (CNN) designed for image classification tasks, featuring a lightweight structure with small kernel sizes, efficient depthwise separable convolutions, and an emphasis on computational efficiency and performance, aimed at achieving strong results on mobile and edge devices with limited computational resources.",
    "The MobileNetV3Large architecture is a deep convolutional neural network (CNN) designed for image classification tasks, featuring a lightweight structure with small kernel sizes, efficient depthwise separable convolutions, and an emphasis on computational efficiency and performance, aimed at achieving strong results on mobile and edge devices with limited computational resources.",
    "The InceptionV3 architecture is a deep convolutional neural network (CNN) designed for image classification tasks, featuring a complex structure with multiple parallel paths, efficient factorization methods, and an emphasis on computational efficiency and performance, aimed at achieving strong results on large-scale image datasets.",
    "The ResNet50V2 architecture is a deep convolutional neural network (CNN) designed for image classification tasks, featuring a modernized ResNet-inspired structure with bottleneck blocks, efficient skip connections, and an optimized design for both computational efficiency and performance, aimed at achieving strong results on large-scale image datasets.",
    "The EfficientNetB0 architecture is a deep convolutional neural network (CNN) designed for image classification tasks, featuring a lightweight structure with small kernel sizes, efficient depthwise separable convolutions, and an emphasis on computational efficiency and performance, aimed at achieving strong results on mobile and edge devices with limited computational resources.",
    "The ResNet18 architecture is a deep convolutional neural network (CNN) designed for image classification tasks, featuring a modernized ResNet-inspired structure with bottleneck blocks, efficient skip connections, and an optimized design for both computational efficiency and performance, aimed at achieving strong results on large-scale image datasets."
)

ENUM_CLASS_DOCS(TRexTask_t,
    "No task forced. Auto-select.",
    "Load an existing .pv file and track / edit individuals.",
    "Convert source material to .pv file.",
    "Annotate video or image source material.",
    "Save .rst parameter documentation files to the output folder."
)

ENUM_CLASS_DOCS(gpu_torch_device_t,
    "The device is automatically chosen by PyTorch.",
    "Use a CUDA device (requires an NVIDIA graphics card).",
    "Use a METAL device (requires an Apple Silicone Mac).",
    "Use the CPU (everybody should have this)."
)

static void apply_whitelist(const Deprecation& obj, std::string_view val, sprite::Map& map)
{
    auto values = Meta::fromStr<std::vector<float>>((std::string)val);
    auto r = obj.replacement.value();
    
    if(values.size() == 4) {
        map[r] = track::ShapeList{{
            {
                Vec2(values[0], values[1]),
                Vec2(values[0] + values[2], values[1]),
                Vec2(values[0] + values[2], values[1] + values[3]),
                Vec2(values[0], values[1] + values[3])
            }
        }};
        
    } else
        throw InvalidArgumentException("Invalid number of values while trying to correct ",val," deprecated parameter from ",obj.name," to ",r,".");
}

static void apply_whitelist_rects(const Deprecation& obj, std::string_view val, sprite::Map& map)
{
    auto values = Meta::fromStr<std::vector<Bounds>>((std::string)val);
    track::ShapeList value;
    
    for(auto v : values) {
        value.push_back({
            v.pos(), v.pos() + Vec2(v.width, 0),
            v.pos() + v.size(),
            v.pos() + Vec2(0, v.height)
        });
    }
    
    map[obj.replacement.value()] = value;
}

static void apply_output_npz(const Deprecation& obj, std::string_view val, sprite::Map& map)
{
    auto options = GlobalSettings::LoadOptions{
        .source = sprite::MapSource("deprecations"),
        .deprecations = deprecations(),
        .access = AccessLevelType::SYSTEM,
        .target = &map
    };
    
    auto value = Meta::fromStr<bool>((std::string)val);
    GlobalSettings::load_from_string(obj.replacement.value() + " = " + (value ? "npz" : "csv") + "\n", options);
}

static void apply_match_use_approximate(const Deprecation& obj, std::string_view val, sprite::Map& map)
{
    auto value = Meta::fromStr<bool>((std::string)val);
    auto r = obj.replacement.value();
    auto options = GlobalSettings::LoadOptions{
        .source = sprite::MapSource("deprecations"),
        .deprecations = deprecations(),
        /// this is a security issue in theory
        .access = AccessLevelType::SYSTEM,
        .target = &map
    };
    GlobalSettings::load_from_string(r+" = "+(value ? "approximate" : "accurate")+"\n", options);
}

static void apply_analysis_stop_after(const Deprecation& obj, std::string_view val, sprite::Map& map)
{
    auto r = obj.replacement.value();
    auto options = GlobalSettings::LoadOptions{
        .source = sprite::MapSource("deprecations"),
        .deprecations = deprecations(),
        /// this is a security issue in theory
        .access = AccessLevelType::SYSTEM,
        .target = &map
    };
    GlobalSettings::load_from_string(r+" = [-1,"+(std::string)val+"]\n", options);
}

static void apply_recognition_normalize_direction(const Deprecation& obj, std::string_view val, sprite::Map& map)
{
    bool value = utils::lowercase(val) != "false";
    auto options = GlobalSettings::LoadOptions{
        .source = sprite::MapSource("deprecations"),
        .deprecations = deprecations(),
        /// this is a security issue in theory
        .access = AccessLevelType::SYSTEM,
        .target = &map
    };
    auto r = obj.replacement.value();
    GlobalSettings::load_from_string(r+" = "+Meta::toStr(value ? individual_image_normalization_t::posture : individual_image_normalization_t::none)+"\n", options);
}

static void apply_tracklet_export_difference_images(const Deprecation& obj, std::string_view val, sprite::Map& map)
{
    bool value = utils::lowercase(val) != "true";
    auto options = GlobalSettings::LoadOptions{
        .source = sprite::MapSource("deprecations"),
        .deprecations = deprecations(),
        /// this is a security issue in theory
        .access = AccessLevelType::SYSTEM,
        .target = &map
    };
    auto r = obj.replacement.value();
    GlobalSettings::load_from_string(r+" = "+Meta::toStr(value)+"\n", options);
}

static inline const auto deprecated = std::make_shared<const Deprecations>(std::initializer_list<Deprecations::Entry>{
        {"analysis_paused", "track_pause"},
        {"meta_classes", "detect_classes"},
        {"meta_skeleton", "detect_skeleton"},
        {"detection_type", "detect_type"},
        {"detection_resolution", "detect_resolution"},
        {"model", "detect_model"},
        {"outline_step", "outline_smooth_step"},
        {"outline_smooth_range", "outline_smooth_samples"},
        {"max_frame_distance", "track_max_reassign_time"},
        {"fish_max_reassign_time", "track_max_reassign_time"},
        {"outline_curvature_range", ""},
        {"load_identity_network", ""},
        {"try_network_training_internally", ""},
        {"recognition_enable", ""},
        {"recognition_image_scale", "individual_image_scale"},
        {"recognition_image_size", "individual_image_size"},
        {"network_training_output_size", "individual_image_size"},
        {"gui_save_npy_quit", "auto_quit"},
        {"gui_auto_quit", "auto_quit"},
        {"gui_stop_after", "analysis_range"},
        {"analysis_stop_after", "analysis_range", apply_analysis_stop_after},
        {"track_segment_max_length", "tracklet_max_length"},
        {"track_end_tracklet_for_speed", "tracklet_punish_speeding"},
        {"huge_timestamp_ends_segment", "tracklet_punish_timedelta"},
        {"recognition_segment_add_factor", "accumulation_tracklet_add_factor"},
        {"recognition_save_training_images", "visual_identification_save_images"},
        {"gpu_enable_accumulation", "accumulation_enable"},
        {"gpu_accepted_uniqueness", "accumulation_sufficient_uniqueness"},
        {"gpu_accumulation_max_segments", "accumulation_max_tracklets"},
        {"gpu_accumulation_enable_final_step", "accumulation_enable_final_step"},
        {"fixed_count", ""},
        {"gui_dpi_scale", ""},
        {"output_graphs", "output_fields"},
        {"fish_minmax_size", "detect_size_filter"},
        {"blob_size_range", "detect_size_filter"},
        {"segment_size_filter", "detect_size_filter"},
        {"blob_size_ranges", "track_size_filter"},
        {"fish_max_speed", "track_max_speed"},
        {"max_speed", "track_max_speed"},
        {"fish_speed_decay", "track_speed_decay"},
        {"fish_enable_direction_smoothing", "posture_direction_smoothing"},
        {"fish_use_matching", ""},
        {"fish_time_probability_enabled", "track_time_probability_enabled"},
        {"number_fish", "track_max_individuals"},
        {"outline_remove_loops", ""},
        {"whitelist_rects", "track_include", apply_whitelist_rects},
        {"exclude_rects", "track_ignore", apply_whitelist_rects},
        {"whitelist_rect", "track_include", apply_whitelist},
        {"track_whitelist", "track_include"},
        {"exclude_rect", "track_ignore", apply_whitelist},
        {"track_blacklist", "track_ignore"},
        {"posture_threshold_constant", "track_posture_threshold"},
        {"threshold_constant", "detect_threshold"},
        {"threshold", "detect_threshold"},
        {"use_dilation", "dilation_size"},
        {"recognition_rect", ""},
        //{"recognition_rect", "recognition_shapes", apply_whitelist},
        {"recognition_normalization", "individual_image_normalization"},
        {"recognition_normalize_direction", "individual_image_normalization", apply_recognition_normalize_direction},
        {"match_use_approximate", "match_mode", apply_match_use_approximate},
        {"output_npz", "output_format", apply_output_npz},
        {"gui_heatmap_value_range", "heatmap_value_range"},
        {"gui_heatmap_smooth", "heatmap_smooth"},
        {"gui_heatmap_frames", "heatmap_frames"},
        {"gui_heatmap_dynamic", "heatmap_dynamic"},
        {"gui_heatmap_resolution", "heatmap_resolution"},
        {"gui_heatmap_normalization", "heatmap_normalization"},
        {"gui_heatmap_source", "heatmap_source"},
        {"tracklet_normalize_orientation", "tracklet_normalize"},
        {"tracklet_export_difference_images", "tracklet_force_normal_color", apply_tracklet_export_difference_images},
        {"track_label_confidence_threshold", "track_conf_threshold"},
        {"matching_probability_threshold", "match_min_probability"},
        {"manual_ignore_bdx", "track_ignore_bdx"},
        {"track_absolute_difference", "track_threshold_is_absolute"},
        {"enable_absolute_difference", "detect_threshold_is_absolute"},
        {"categories_min_sample_images", "categories_apply_min_tracklet_length"},
        {"enable_live_tracking", ""},
        {"export_visual_fields", "output_visual_fields"},
        {"output_image_per_tracklet", "output_tracklet_images"},
        {"track_annotations", "track_detect_annotations"},
        {"recognition_border_shrink_percent", ""},
        {"recognition_coeff", ""},
        {"recognition_border_size_rescale", ""},
        {"recognition_smooth_amount", ""},
        {"recognition_shapes", ""},
        {"recognition_border", ""}
});

/**
 * Finds all user-defined pose indexes from output fields.
 * This function accepts the numeric style ("poseX0", "poseY0", "poseV0") and,
 * if keypoint names are provided, the name style (e.g. "poseX_head", "poseY_head", "poseV_head").
 * Numeric fields are recognized regardless of configured keypoint names.
 *
 * @param output_fields The list of existing fields (from SETTING(output_fields)).
 * @return A set of keypoint indexes that the user has defined.
 */
std::set<uint8_t> find_user_defined_pose_fields(
    const std::vector<std::pair<std::string, std::vector<std::string>>>& output_fields)
{
    std::set<uint8_t> user_defined_indexes;
#ifndef NDEBUG
    Print("Debug: Entering find_user_defined_pose_fields, number of fields = ", output_fields.size());
#endif

    auto detect_keypoint_names = READ_SETTING(detect_keypoint_names, track::detect::KeypointNames);
    auto detect_keypoint_format = READ_SETTING(detect_keypoint_format, track::detect::KeypointFormat);
    
    // Always check for numeric style fields.
    for (const auto& [field_name, transforms] : output_fields) {
        if (utils::beginsWith(field_name, "poseX") 
            || utils::beginsWith(field_name, "poseY")
            || utils::beginsWith(field_name, "poseV")) 
        {
#ifndef NDEBUG
            Print("Debug: Processing numeric style field: ", field_name);
#endif
            try {
                uint8_t index = Meta::fromStr<uint8_t>(field_name.substr(5));
#ifndef NDEBUG
                Print("Debug: Parsed index ", static_cast<int>(index), " from field: ", field_name);
#endif
                user_defined_indexes.insert(index);
            }
            catch (...) {
#ifndef NDEBUG
                Print("Debug: Failed to parse numeric index from field: ", field_name);
#endif
            }
        }
    }
    
    // Additionally, if keypoint names are defined, check for name-style fields.
    if (detect_keypoint_names.valid() && detect_keypoint_names.names.has_value()) {
        const std::map<size_t, std::string>& names = *detect_keypoint_names.names;
        for (const auto& [field_name, transforms] : output_fields) {
            if(detect_keypoint_format.n_points > 0) {
                for (size_t i = 0; i < detect_keypoint_format.n_points; ++i) {
                    std::string name = names.contains(i) ? names.at(i) : Meta::toStr(i);
                    std::string expectedX = "poseX_" + name;
                    std::string expectedY = "poseY_" + name;
                    std::string expectedV = "poseV_" + name;
                    if (field_name == expectedX || field_name == expectedY || field_name == expectedV) {
#ifndef NDEBUG
                        Print("Debug: Found user-defined field ", field_name, " corresponding to index ", i);
#endif
                        user_defined_indexes.insert(static_cast<uint8_t>(i));
                    }
                }
            } else {
                for (auto &[i, name] : names) {
                    std::string expectedX = "poseX_" + name;
                    std::string expectedY = "poseY_" + name;
                    std::string expectedV = "poseV_" + name;
                    if (field_name == expectedX || field_name == expectedY || field_name == expectedV) {
#ifndef NDEBUG
                        Print("Debug: Found user-defined field ", field_name, " corresponding to index ", i);
#endif
                        user_defined_indexes.insert(static_cast<uint8_t>(i));
                    }
                }
            }
        }
    }
#ifndef NDEBUG
    Print("Debug: Exiting find_user_defined_pose_fields, found indexes count: ", user_defined_indexes.size());
#endif
    return user_defined_indexes;
}

/**
 * Generates X/Y/V pose fields using "poseX_<name>", "poseY_<name>", "poseV_<name>"
 * for named keypoints, and "poseX<index>", "poseY<index>", "poseV<index>" for unnamed keypoints.
 *
 * @return A vector of all possible pose fields.
 */
std::tuple<std::vector<size_t>, std::vector<std::pair<std::string, std::vector<std::string>>>> list_auto_pose_fields()
{
#ifndef NDEBUG
    Print("Debug: Entering list_auto_pose_fields");
#endif
    /// return empty array if automatically generating the fields is disabled.
    if (not BOOL_SETTING(output_auto_pose)) {
#ifndef NDEBUG
        Print("Debug: Auto pose field generation is disabled (output_auto_pose is false).");
#endif
        return {};
    }
    
    // Retrieve the YOLO classes from a global setting:
    auto detect_keypoint_format = READ_SETTING(detect_keypoint_format, track::detect::KeypointFormat);
    auto detect_keypoint_names  = READ_SETTING(detect_keypoint_names, track::detect::KeypointNames);
#ifndef NDEBUG
    Print("Debug: Retrieved detect_keypoint_format=", detect_keypoint_format,
          " detect_keypoint_names=", detect_keypoint_names);
#endif
    
    if(not detect_keypoint_format.valid()) {
        throw RuntimeError("No valid detect_keypoint_format set. Cannot automatically determine keypoint indexes.");
        return {};
    }
    
    std::vector<std::pair<std::string, std::vector<std::string>>> auto_pose_fields;
    std::vector<size_t> indexes;
    
    // For each keypoint index, if a name is provided for that index, use it; otherwise, use default naming.
    for (size_t i = 0; i < detect_keypoint_format.n_points; ++i) {
        std::string x_field, y_field, v_field;
        if (auto name = detect_keypoint_names.name(i);
            name.has_value())
        {
            x_field = "poseX_" + *name;
            y_field = "poseY_" + *name;
            v_field = "poseV_" + *name;
#ifndef NDEBUG
            Print("Debug: Adding auto pose fields for keypoint: ", *name);
#endif
        } else {
            x_field = "poseX" + Meta::toStr(i);
            y_field = "poseY" + Meta::toStr(i);
            v_field = "poseV" + Meta::toStr(i);
#ifndef NDEBUG
            Print("Debug: Adding auto pose fields for index: ", i);
#endif
        }
        auto_pose_fields.emplace_back(x_field, std::vector<std::string>{"RAW"});
        indexes.push_back(i);
        auto_pose_fields.emplace_back(y_field, std::vector<std::string>{"RAW"});
        indexes.push_back(i);
        auto_pose_fields.emplace_back(v_field, std::vector<std::string>{"RAW"});
        indexes.push_back(i);
    }

#ifndef NDEBUG
    Print("Debug: Exiting list_auto_pose_fields, total auto pose fields generated: ", auto_pose_fields.size());
#endif
    return {indexes, auto_pose_fields};
}

/**
 * Given the current output_fields setting, returns only the missing auto-generated pose fields
 * that the user has not explicitly defined.
 *
 * @return A vector of newly needed pose fields.
 */
std::vector<std::pair<std::string, std::vector<std::string>>> add_missing_pose_fields()
{
#ifndef NDEBUG
    Print("Debug: Entering add_missing_pose_fields");
#endif
    // 1) Gather all automatically generated pose fields.
    auto [auto_field_indexes, auto_fields] = list_auto_pose_fields();
#ifndef NDEBUG
    Print("Debug: Auto-generated pose fields count: ", auto_fields.size());
#endif

    // 2) Get the user-defined fields from settings.
    auto current_fields = SETTING(output_fields)
        .value<std::vector<std::pair<std::string, std::vector<std::string>>>>();
#ifndef NDEBUG
    Print("Debug: Current output fields count: ", current_fields.size());
#endif
    auto user_defined_indexes = find_user_defined_pose_fields(current_fields);
#ifndef NDEBUG
    Print("Debug: User-defined pose indexes count: ", user_defined_indexes.size());
#endif
    
    // 3) Collect missing pose fields.
    std::vector<std::pair<std::string, std::vector<std::string>>> needed;
    needed.reserve(auto_fields.size());
    for (const auto&& [field_index, field_props] : Zip::Zip( auto_field_indexes, auto_fields ))
    {
        const auto& [field_name, transforms] = field_props;
        
        try {
#ifndef NDEBUG
            Print("Debug: Checking auto field ", field_name, " with index ", static_cast<int>(field_index));
#endif
            if (user_defined_indexes.find(field_index) == user_defined_indexes.end()) {
#ifndef NDEBUG
                Print("Debug: Field ", field_name, " is missing from user-defined fields, adding to needed list");
#endif
                needed.push_back({field_name, transforms});
            }
        }
        catch (...) {
#ifndef NDEBUG
            Print("Debug: Failed to parse numeric index from field: ", field_name);
#endif
        }
    }
#ifndef NDEBUG
    Print("Debug: Exiting add_missing_pose_fields, missing fields count: ", needed.size());
#endif
    return needed;
}

individual_image_normalization_t::Class valid_individual_image_normalization(individual_image_normalization_t::Class base) {
    const auto n = base != individual_image_normalization_t::none ? base : READ_SETTING(individual_image_normalization, individual_image_normalization_t::Class);
    const auto normalize = n == individual_image_normalization_t::posture && not BOOL_SETTING(calculate_posture) ? individual_image_normalization_t::moments :  n;
    return normalize;
}

file::Path conda_environment_path() {
#ifdef COMMONS_PYTHON_EXECUTABLE
    auto compiled_path = file::Path(COMMONS_PYTHON_EXECUTABLE).is_regular() ? file::Path(COMMONS_PYTHON_EXECUTABLE).remove_filename().str() : file::Path(COMMONS_PYTHON_EXECUTABLE).str();
    if(compiled_path == "CONDA_PREFIX")
        compiled_path = "";
#if defined(__linux__) || defined(__APPLE__)
    if(utils::endsWith(compiled_path, "/bin"))
        compiled_path = file::Path(compiled_path).remove_filename().str();
#endif
#else
    std::string compiled_path = "";
#endif
    auto home = READ_SETTING_WITH_DEFAULT(python_path, file::Path()).str();
    if(file::Path(home).is_regular())
        home = file::Path(home).remove_filename().str();
#if defined(__linux__) || defined(__APPLE__)
    if(utils::endsWith(home, "/bin"))
        home = file::Path(home).remove_filename().str();
#endif

    if(is_in(home, "CONDA_PREFIX", "", compiled_path)) {
#ifndef NDEBUG
        if(!GlobalSettings::is_runtime_quiet())
            Print("Reset conda prefix ",home," / ",compiled_path);
#endif
        auto conda_prefix = getenv("CONDA_PREFIX");
        
        if(conda_prefix) {
            // we are inside a conda environment
            home = conda_prefix;
        } else if(utils::contains(GlobalSettings::read_value_with_default("wd", file::Path()).str(), "envs"+Meta::toStr(file::Path::os_sep()))) {
            auto folders = utils::split(GlobalSettings::read_value_with_default("wd", file::Path()).str(), file::Path::os_sep());
            std::string previous = "";
            home = "";
            
            for(auto &folder : folders) {
                home += folder;
                
                if(previous == "envs") {
                    break;
                }
                
                home += file::Path::os_sep();
                previous = folder;
            }
        }
    } else
        home = compiled_path;
    
    //if(!SETTING(quiet))
    //    Print("Set conda environment path = ",home);
    return home;
}
    
    const Deprecations& deprecations() {
        return *deprecated;
    }
    
#define PYTHON_TIPPS ""
#ifdef WIN32
#define PYTHON_TIPPS " (containing pythonXX.exe)"
#endif

void execute_settings_string(const std::string &content, const file::Path& source, AccessLevelType::Class level, const std::vector<std::string>& exclude) {
    try {
        GlobalSettings::write([&](Configuration& config){
            GlobalSettings::load_from_string(content, {
                .source = source,
                .access = level,
                .correct_deprecations = true,
                .exclude = exclude,
                .target = &config.values
            });
        });
        //default_config::load_string_with_deprecations(source, content, GlobalSettings::map(), level, exclude);
        
    } catch(const cmn::illegal_syntax& e) {
        FormatError("Illegal syntax in settings file.");
        return;
    }
}

bool execute_settings_file(const file::Path& source, AccessLevelType::Class level, const std::vector<std::string>& exclude) {
    if(source.exists()) {
        DebugHeader("LOADING ", source);
        try {
            auto content = source.read_file();
            execute_settings_string(content, source, level, exclude);
            
        } catch(const cmn::illegal_syntax& e) {
            FormatError("Illegal syntax in settings file.");
            return false;
        }
        DebugHeader("LOADED ", source);
        return true;
    }
    
    return false;
}
    
    void get(Configuration& config)
    {
        constexpr auto STARTUP = AccessLevelType::STARTUP;
        constexpr auto SYSTEM = AccessLevelType::SYSTEM;
        constexpr auto LOAD = AccessLevelType::LOAD;
        constexpr auto INIT = AccessLevelType::INIT;
        constexpr auto PUBLIC = AccessLevelType::PUBLIC;
        
        using namespace settings;
        Adding adding(config);
        config.deprecations = deprecated;
        
        CONFIG("app_name", std::string("TRex"), "Name of the application.", SYSTEM);
        CONFIG("quiet", false, "Disables most terminal outputs.", SYSTEM);
        CONFIG("app_check_for_updates", app_update_check_t::none, "If enabled, the application will regularly check for updates online (`https://api.github.com/repos/mooch443/trex/releases`).");
        CONFIG("app_last_update_check", uint64_t(0), "Time-point of when the application has last checked for an update.", SYSTEM);
        CONFIG("app_last_update_version", std::string(), "Last release tag observed during the most recent update check.", SYSTEM);
        CONFIG("version", std::string(g_GIT_DESCRIBE_TAG)+(std::string(g_GIT_CURRENT_BRANCH) != "main" ? "_"+std::string(g_GIT_CURRENT_BRANCH) : ""), "Current application version.", SYSTEM);
        CONFIG("build_architecture", std::string(g_TREX_BUILD_ARCHITECTURE), "The architecture this executable was built for.", SYSTEM);
        CONFIG("build_type", std::string(g_TREX_BUILD_TYPE), "The mode the application was built in.", SYSTEM);
        CONFIG("build_is_debug", std::string(compile_mode_name()), "If built in debug mode, this will show 'debug'.", SYSTEM);
        CONFIG("build_cxx_options", std::string(g_TREX_BUILD_CXX_OPTIONS), "The mode the application was built in.", SYSTEM);
        CONFIG("build", std::string(), "Current build version", SYSTEM);
        CONFIG("cmd_line", std::string(), "An approximation of the command-line arguments passed to the program.", SYSTEM);
        CONFIG("wd", file::Path(), "Application directory used to locate bundled resources.", SYSTEM);
        CONFIG("ffmpeg_path", file::Path(), "Path to an ffmpeg executable file. This is used for converting videos after recording them (from the GUI). It is not a critical component of the software, but mostly for convenience.");
        CONFIG("blobs_per_thread", 150.f, "Number of blobs for which properties will be calculated per thread.");
        CONFIG("history_matching_log", file::Path(), "If this is set to a valid html file path, a detailed matching history log will be written to the given file for each frame.");
        CONFIG("filename", file::Filename{}, "Name of the converted video (.pv), without directory components or source patterns. Use `output_dir` to choose the output directory and `output_prefix` to choose a subdirectory.", LOAD);
        CONFIG("source", file::PathArray(), "This is the (video) source for the current session. Typically this would point to the original video source of `filename`.", LOAD);
        CONFIG("output_dir", Path(""), "Root directory for converted recordings and other outputs. By default, outputs go in the same directory as the source/original video file, or the launch directory (e.g. for a camera or relative `output_dir`). Can be set in the command-line via `-d <path>`.", INIT);
        CONFIG("data_prefix", Path("data"), "Subfolder (below `output_dir`) where the exported NPZ or CSV files will be saved (see `output_fields`).");
        CONFIG("settings_file", Path(""), "Name of the settings file. By default, this will be set to `filename`.settings in the same folder as `filename`.", LOAD);
        CONFIG("python_path", Path(COMMONS_PYTHON_EXECUTABLE), "Path to the python home folder" PYTHON_TIPPS ". If left empty, the user is required to make sure that all necessary libraries are in-scope the PATH environment variable.", STARTUP);

        CONFIG("frame_rate", uint32_t(0), "Specifies the frame rate of the video. It is used e.g. for playback speed and certain parts of the matching algorithm. Will be set by the metadata of the video. If you want to set a custom frame rate, different from the video metadata, you should set it during conversion. This guarantees that the timestamps generated will match up with your custom framerate during tracking. For live Basler capture, set `cam_framerate`.", LOAD);
        CONFIG("track_enforce_frame_rate", true, "Enforce the `frame_rate` and override the frame_rate provided by the video file for calculating kinematic properties and probabilities. If this is not enabled, `frame_rate` is only a cosmetic property that influences the GUI and not exported data (for example).");
        
        CONFIG("calculate_posture", true, "Enables or disables posture calculation. Can only be set before the video is analysed (e.g. in a settings file or as a startup parameter).");
        
        CONFIG("meta_encoding", meta_encoding_t::rgb8, "The encoding used for the given .pv video.");
        CONFIG("detect_classes", cmn::blob::MaybeObjectClass_t{}, "Class names for object classification in video during conversion.", PUBLIC, {cmn::blob::MaybeObjectClass_t{cmn::blob::ObjectClass_t{{0, "fish"}, {1, "debris"}}}});
        CONFIG("detect_skeleton", std::optional<blob::Pose::Skeletons>{}, "Skeletons to be used when displaying pose data. It maps class names (from `detect_classes`) to skeletons (e.g. `{'shark':[[1,2]], ...}`). Each skeleton is an array of pairs `[<joint_id_1>,<joint_id_2>]`.", PUBLIC, std::optional<std::optional<blob::Pose::Skeletons>>{std::optional<blob::Pose::Skeletons>{
            blob::Pose::Skeletons{
                ._skeletons = {{"person", std::vector<blob::Pose::Skeleton::Connection>{
                    {0, 1, "Nose to Left Eye"},
                    {0, 2, "Nose to Right Eye"},
                    {1, 3, "Left Eye to Ear"},
                    {2, 4, "Right Eye to Ear"},
                    {5, 6, "Left to Right Shoulder"},
                    {5, 7, "Left Upper Arm"},
                    {7, 9, "Left Forearm"},
                    {6, 8, "Right Upper Arm"},
                    {8, 10, "Right Forearm"},
                    {5, 11, "Left Shoulder to Hip"},
                    {6, 12, "Right Shoulder to Hip"},
                    {11, 12, "Left to Right Hip"},
                    {11, 13, "Left Thigh"},
                    {13, 15, "Left Shin"},
                    {12, 14, "Right Thigh"},
                    {14, 16, "Right Shin"}
                }}}
            }
        }});
        CONFIG("meta_source_path", file::PathArray(), "Original conversion source (a video path, pattern, ordered file list, or camera name), saved as recording metadata.");
        CONFIG("meta_species", std::string(""), "Name of the species used.");
        CONFIG("meta_age_days", long_t(-1), "Age of the individuals used in days.");
        CONFIG("meta_conditions", std::string(""), "Treatment name.");
        CONFIG("meta_misc", std::string(""), "Other information.");
        CONFIG("meta_cmd", std::string(""), "Command-line of the framegrabber when conversion was started.", SYSTEM);
        CONFIG("meta_build", std::string(""), "The current commit hash. The video is branded with this information for later inspection of errors that might have occured.", SYSTEM);
        CONFIG("crop_offsets", CropOffsets(), "Percentage offsets [left, top, right, bottom] that will be cut off the input images (e.g. [0.1,0.1,0.5,0.5] will remove 10%% from the left and top and 50%% from the right and bottom and the video will be 60%% smaller in X and Y).");
        CONFIG("meta_video_size", Size2(), "Resolution of the original video.", LOAD);
        CONFIG("meta_video_scale", float(1), "Scale applied to the original video / footage.", LOAD);
        CONFIG("meta_conversion_time", std::string(""), "This contains the time of when this video was converted / recorded as a string.", LOAD);
        CONFIG("meta_real_width", Float2_t(0), "Used to calculate the `cm_per_pixel` conversion factor, relevant for e.g. converting the speed of individuals from px/s to cm/s (to compare to `track_max_speed` which is given in cm/s). By default set to 30 if no other values are available (e.g. via command-line). This variable should reflect actual width (in cm) of what is seen in the video image. For example, if the video shows a tank that is 50cm in X-direction and 30cm in Y-direction, and the image is cropped exactly to the size of the tank, then this variable should be set to 50.", INIT);
        CONFIG("cm_per_pixel", Float2_t(0), "The ratio of `meta_real_width / video_width` that is used to convert pixels to centimeters. Will be automatically calculated based on a meta-parameter saved inside the video file (`meta_real_width`) and does not need to be set manually.");
        CONFIG("video_length", uint64_t(0), "The length of the video in frames", LOAD);
        CONFIG("video_size", Size2(-1), "The dimensions of the currently loaded video.", LOAD);
        CONFIG("video_info", std::string(), "Information on the current video as provided by PV.", SYSTEM);
        
        /*
         * According to @citation the average zebrafish larvae weight would be >200mg after 9-week trials.
         * So this is most likely over-estimated.
         *
         * Siccardi AJ, Garris HW, Jones WT, Moseley DB, D’Abramo LR, Watts SA. Growth and Survival of Zebrafish (Danio rerio) Fed Different Commercial and Laboratory Diets. Zebrafish. 2009;6(3):275-280. doi:10.1089/zeb.2008.0553.
         */
        CONFIG("meta_mass_mg", float(200), "Used for exporting event-energy levels.");
        CONFIG("nowindow", false, "Prevents TRex from creating a GUI. This is a startup-only command-line option, for example `trex -i video.pv -nowindow`. A `nowindow` value in a `.settings` file is intentionally ignored so that opening a saved configuration cannot unexpectedly suppress the GUI.", STARTUP);
        CONFIG("track_background_subtraction", false, "If enabled, objects in .pv videos will first be contrasted against the background before thresholding (background_colors - object_colors). `track_threshold_is_absolute` then decides whether this term is evaluated in an absolute or signed manner.");
        CONFIG("use_differences", false, "This should be set to false unless when using really old files.");
        //config["debug_probabilities"] = false;
        CONFIG("track_pause", false, "Halts the analysis.");
        CONFIG("limit", 0.09f, "Limit for tailbeat event detection.");
        CONFIG("event_min_peak_offset", 0.15f, "Minimum peak offset used by tailbeat event detection.");
        CONFIG("exec", file::Path(), "This can be set to the path of an additional settings file that is executed after the normal settings file.", STARTUP);
        CONFIG("error_terminate", false, "Internal error flag. If set, the application exits with a non-zero status code.", SYSTEM);
        CONFIG("terminate", false, "If set to true, the application terminates.", SYSTEM);
        
        //CONFIG("gui_transparent_background", false, "If enabled, fonts might look weird but you can record movies (and images) with transparent background (if gui_background_color.alpha is < 255).");
        
        CONFIG("gui_interface_scale", Float2_t(1), "Scales the whole interface. A value greater than 1 will make it smaller.", SYSTEM);
        CONFIG("gui_max_path_time", float(3), "Length (in time) of the trails shown in GUI.");
        
        CONFIG("gui_draw_only_filtered_out", false, "Only show filtered out blob texts.");
        CONFIG("gui_show_tiles", false, "If enabled, the gui will show red lines representing the tiles used during detection (if e.g. `detect_tile_target_width` is set). The visuals will depend on the current setting - i.e. how it would tile the image if the conversion were to be run again under the current settings.");
        CONFIG("gui_show_timeline", true, "If enabled, the timeline (top of the screen) will be shown in the tracking view.");
        CONFIG("gui_source_video_frame", Frame_t(0u), "Best information the system has on which frame index in the original video the given `gui_frame` corresponds to (integrated into the pv file starting from V_9).", SYSTEM);
        CONFIG("gui_frame", Frame_t(0u), "The currently selected frame. `gui_displayed_frame` might differ, if loading from file is currently slow.");
        CONFIG("gui_show_skeletons", true, "Shows / hides keypoint data being shown in the graphical interface.");
        CONFIG("gui_displayed_frame", Frame_t(0u), "The currently visible frame.");
//#ifdef TREX_ENABLE_EXPERIMENTAL_BLUR
        CONFIG("gui_macos_blur", false, "MacOS supports a blur filter that can be applied to make unselected individuals look more interesting. Purely a visual effect. Does nothing on other operating systems.");
//#endif
        CONFIG("gui_faded_brightness", uchar(255), "The alpha value of tracking-related elements when timeline is hidden (0-255).");
        CONFIG("gui_equalize_blob_histograms", false, "Equalize histograms of blobs wihtin videos (makes them more visible).");
        CONFIG("gui_show_video_background", true, "If available, show an animated background of the original video.");
        CONFIG("gui_show_heatmap", false, "Showing a heatmap per identity, normalized by maximum samples per grid-cell.");
        CONFIG("gui_show_individual_preview", true, "Shows preview images for all selected individuals as they would be processed during network training, based on settings like `individual_image_size`, `individual_image_scale` and `individual_image_normalization`.");
        CONFIG("gui_blob_label", std::string("{if:{dock}:{name} :''}{if:{active}:<a>:''}{real_size}<white>{if:{equal:1:{global.cm_per_pixel}}:px:cm}²</white>{if:{split}: <gray>split</gray>:''}{if:{tried_to_split}: <orange>split tried</orange>:''}{if:{prediction}: {prediction}:''}{if:{instance}: <gray>instance</gray>:''}{if:{dock}:{if:{filter_reason}: [<gray>{filter_reason}</gray>]:''}:''}{if:{active}:</a>:''}{if:{category}: {category}:''} {if:{p_for_primary}:p':'<nr>{round:{*:{p_for_primary}:100}}</nr>%:''}"), "This is what the graphical user interface displays as a label for each blob in raw view. Replace this with {help} to see available variables.");
        CONFIG("gui_fish_label", std::string("{if:{not:{has_pred}}:{name}:{if:{equal:{at:0:{max_pred}}:{id}}:<green>{name}</green>:<red>{name}</red> <i>loc</i>[<c><nr>{at:0:{max_pred}}</nr>:<nr>{int:{*:100:{at:1:{max_pred}}}}</nr><i>%</i></c>]}}{if:{tag}: <a>tag':'{tag.id} ({dec:2:{tag.p}})</a>:''}{if:{average_category}: <nr>{average_category}</nr>:''}{if:{&&:{category}:{not:{equal:{category}:{average_category}}}}: <b><i>{category}</i></b>:''}"), "This is what the graphical user interface displays as a label for each individual. Replace this with {help} to see the available variables.");
        CONFIG("heatmap_ids", std::vector<track::Idx_t>(), "Add ID numbers to this array to exclusively display heatmap values for those individuals.");
        CONFIG("heatmap_value_range", Range<double>(-1, -1), "Give a custom value range that is used to normalize heatmap cell values.");
        CONFIG("heatmap_smooth", double(0.05), "Value between 0 and 1, think of as `heatmap_smooth` times video-width, indicating the maximum upscaled size of the heatmaps shown in the tracker. Makes them prettier, but maybe much slower.");
        CONFIG("heatmap_normalization", heatmap_normalization_t::cell, "Normalization used for the heatmaps. If `value` is selected, then the maximum of all values encountered will be used to normalize the average of each cell. If `cell` is selected, the sum of each cell will be divided by the maximum cell value encountered.");
        CONFIG("heatmap_frames", uint32_t(0), "If `heatmap_dynamic` is enabled, this variable determines the range of frames that are considered. If set to 0, all frames up to the current frame are considered. Otherwise, this number determines the number of frames previous to the current frame that are considered.");
        CONFIG("heatmap_dynamic", false, "If enabled the heatmap will only show frames before the frame currently displayed in the graphical user interface.");
        CONFIG("heatmap_resolution", uint32_t(64), "Square resolution of individual heatmaps displayed with `gui_show_heatmap`. Will generate a square grid, each cell with dimensions (video_width / N, video_height / N), and sort all positions of each identity into it.");
        CONFIG("heatmap_source", std::string(), "If empty, the source will simply be an individuals identity. Otherwise, information from export data sources will be used.");
        CONFIG("gui_mode", gui::mode_t::tracking, "The currently used display mode for the GUI.");
        CONFIG("panic_button", int(0), "42");
        CONFIG("gui_run", false, "When set to true, the GUI starts playing back the video and stops once it reaches the end, or is set to false.");
        CONFIG("gui_show_match_modes", false, "Shows the match mode used for every tracked object. Green is 'approximate', yellow is 'hungarian', and red is 'created/loaded'.");
        CONFIG("gui_show_only_unassigned", false, "Showing only unassigned objects.");
        CONFIG("gui_show_memory_stats", false, "Showing or hiding memory statistics.");
        CONFIG("gui_show_outline", true, "Showing or hiding individual outlines in tracking view.");
        CONFIG("gui_show_midline", true, "Showing or hiding individual midlines in tracking view.");
        CONFIG("gui_show_shadows", true, "Showing or hiding individual shadows in tracking view.");
        CONFIG("gui_outline_thickness", uint8_t(1), "The thickness of outline / midlines in the GUI.");
        CONFIG("gui_show_texts", true, "Showing or hiding individual identity (and related) texts in tracking view.");
        CONFIG("gui_show_centroid", true, "Showing or hiding the centroid of tracked objects.");
        CONFIG("gui_show_matching_info", true, "Showing or hiding probabilities for relevant blobs in the info card if an individual is selected.");
        CONFIG("gui_show_misc_metrics", true, "Showing or hiding some metrics for a selected individual in the info card.");
        CONFIG("gui_show_autoident_controls", false, "Showing or hiding controls for removing forced auto-ident in the info card if an individual is selected.");
        CONFIG("gui_show_infocard", true, "Showing / hiding some facts about the currently selected individual on the top left of the window.");
        CONFIG("gui_show_timing_stats", false, "Showing / hiding rendering information.");
        CONFIG("gui_show_blobs", true, "Showing or hiding individual raw blobs in tracking view (are always shown in RAW mode).");
        CONFIG("gui_show_paths", true, "Equivalent to the checkbox visible in GUI on the bottom-left.");
        CONFIG("gui_show_pixel_grid", false, "Shows the proximity grid generated for all blobs, which is used for history splitting.");
        CONFIG("gui_show_selections", true, "Show/hide circles around selected individual.");
        CONFIG("gui_show_inactive_individuals", false, "Show/hide individuals that have not been seen for longer than `track_max_reassign_time`.");
        //config["gui_show_texts"] = true;
        CONFIG("gui_show_histograms", false, "Equivalent to the checkbox visible in GUI on the bottom-left.");
        CONFIG("gui_show_posture", false, "Show/hide the posture window on the top-right.");
        CONFIG("gui_show_export_options", false, "Show/hide the export options widget.");
        CONFIG("gui_show_annotation_export_options", false, "Show/hide the annotation dataset export widget.");
        CONFIG("gui_show_detect_annotation_import_options", false, "Show/hide the detect-annotation dataset import widget.");
        CONFIG("gui_show_visualfield_ts", false, "Show/hide the visual field time series.");
        CONFIG("gui_show_visualfield", false, "Show/hide the visual field rays.");
        CONFIG("gui_show_uniqueness", false, "Show/hide uniqueness overview after training.");
        CONFIG("gui_show_probabilities", false, "Show/hide probability visualisation when an individual is selected.");
        CONFIG("gui_show_cliques", false, "Show/hide cliques of potentially difficult tracking situations.");
        //CONFIG("gui_show_manual_matches", true, "Show/hide manual matches in path.");
        CONFIG("gui_show_graph", false, "Show/hide the data time-series graph.");
        CONFIG("gui_show_number_individuals", false, "Show/hide the #individuals time-series graph.");
        CONFIG("gui_show_recognition_summary", false, "Show/hide confusion matrix (if network is loaded).");
        CONFIG("gui_show_dataset", false, "Show/hide detailed dataset information on-screen.");
        //CONFIG("gui_show_recognition_bounds", true, "Shows what is contained within tht recognition boundary as a cyan background. (See `recognition_border` for details.)");
        CONFIG("gui_show_boundary_crossings", true, "If set to true (and the number of individuals is set to a number > 0), the tracker will show whenever an individual enters the recognition boundary. Indicated by an expanding cyan circle around it.");
        CONFIG("gui_show_detailed_probabilities", false, "Show/hide detailed probability stats when an individual is selected.");
        CONFIG("gui_playback_speed", float(1.f), "Playback speed when pressing SPACE.");
        CONFIG("gui_wait_for_background", true, "Sacrifice video playback speed to wait for the background video the load in. This only applies if the background is actually displayed (`gui_show_video_background`).");
        CONFIG("gui_wait_for_pv", true, "Sacrifice video playback speed to wait for the pv file the load in.");
        CONFIG("gui_show_midline_histogram", false, "Displays a histogram for midline lengths.");
        CONFIG("gui_auto_scale", false, "If set to true, the tracker will always try to zoom in on the whole group. This is useful for some individuals in a huge video (because if they are too tiny, you cant see them and their posture anymore).");
        CONFIG("gui_auto_scale_focus_one", true, "If set to true (and `gui_auto_scale` set to true, too), the tracker will zoom in on the selected individual, if one is selected.");
        CONFIG("gui_pose_smoothing", Frame_t(0), "Blending between the current and previous / future frames for displaying smoother poses in the graphical user-interface. This does not affect data output.");
        CONFIG("gui_timeline_alpha", uchar(200), "Determines the Alpha value for the timeline / tracklets display.");
        CONFIG("gui_background_color", gui::Color(0,0,0,255), "Values < 255 will make the background (or video background) more transparent in standard view. This might be useful with very bright backgrounds.");
        CONFIG("gui_fish_color", std::string("identity"), "Color source for individuals in tracking view. Use `identity` for ID colors, `viridis` for difference-image coloring, or an output field name (for example `SPEED`, `X`, `Y`).");
        CONFIG("gui_single_identity_color", gui::Transparent, "If set to something else than transparent, all individuals will be displayed with this color.");
        CONFIG("gui_zoom_limit", Size2(300, 300), "Minimum zoom-box size in pixels `[width,height]` used by auto zoom and polygon zoom.");
        CONFIG("gui_zoom_polygon", std::vector<Vec2>{}, "If this is non-empty, the view will be zoomed in on the center of the polygon with approximately the dimensions of the polygon.");

#ifdef __APPLE__
        auto default_recording_t = gui_recording_format_t::mp4;
#else
        auto default_recording_t = gui_recording_format_t::mp4;
#endif

        CONFIG("gui_recording_format", default_recording_t, "Sets the format for recording mode (when R is pressed in the GUI). Supported formats are 'avi', 'jpg' and 'png'. JPEGs have 75%% compression, AVI is using MJPEG compression.");
        CONFIG("gui_is_recording", false, "Is set to true when recording is active.", SYSTEM);
        CONFIG("gui_happy_mode", false, "If `calculate_posture` is enabled, enabling this option likely improves your experience with TRex.");
        CONFIG("individual_names", std::map<track::Idx_t, std::string>{}, "A map of `{individual-id: \"individual-name\", ...}` that names individuals in the GUI and exported data.");
        CONFIG("individual_prefix", std::string("id"), "The prefix that is added to all the files containing certain IDs. So individual 0 will turn into '[prefix]0' for all the npz files and within the program.");
        CONFIG("outline_approximate", uint8_t(3), "If this is a number > 0, the outline detected from the image will be passed through an elliptical fourier transform with `outline_approximate` number of coefficients. When the given number is sufficiently low, the outline will be smoothed significantly (and more so for lower numbers of coefficients).");
        CONFIG("outline_holes_approximate", uint8_t(0), "If this number is > 0, the holes (potential) inside outlines will be passed through an elliptical fourier transform with `outline_holes_approximate` number of coefficients. The lower the number (>0) the lower the detail will be. 1 means essentially a directed standard ellipse.");
        CONFIG("outline_smooth_step", uint8_t(1), "Jump over N outline points when smoothing (reducing accuracy).");
        CONFIG("outline_smooth_samples", uint8_t(4), "Use N samples for smoothing the outline. More samples will generate a smoother (less detailed) outline.");
        CONFIG("outline_curvature_range_ratio", float(0.03), "Determines the ratio between number of outline points and distance used to calculate its curvature. Program will look at index +- `ratio * size()` and calculate the distance between these points (see posture window red/green color).");
        CONFIG("midline_walk_offset", float(0.025), "This percentage of the number of outline points is the amount of points that the midline-algorithm is allowed to move left and right upon each step. Higher numbers will make midlines more straight, especially when extremities are present (that need to be skipped over), but higher numbers will also potentially decrease accuracy for less detailed objects.");
        CONFIG("midline_stiff_percentage", float(0.15), "Percentage of the midline that can be assumed to be stiff. If the head position seems poorly approximated (straighened out too much), then decrease this value.");
        CONFIG("midline_resolution", uint32_t(25), "Number of midline points that are saved. Higher number increases detail.");
        CONFIG("posture_head_percentage", float(0.1), "The percentage of the midline-length that the head is moved away from the front of the body.");
        CONFIG("posture_closing_steps", uint8_t(0), "When enabled (> 0), posture will be processed using a combination of erode / dilate in order to close holes in the shape and get rid of extremities. An increased number of steps will shrink the shape, but will also be more time intensive.");
        CONFIG("posture_closing_size", uint8_t(2), "The kernel size for erosion / dilation of the posture algorithm. Only has an effect with  `posture_closing_steps` > 0.");
        CONFIG("outline_resample", float(1), "Spacing between outline points in pixels (`0<value<255`), after resampling the outline. A lower value here can drastically increase the number of outline points being generated (and decrease analysis speed), while a higher value is going to do the opposite. By default this value is 1-pixel, meaning that there is no artificial interpolation or down-sampling.");
        CONFIG("outline_use_dft", true, "If enabled, the program tries to reduce outline noise by convolution of the curvature array with a low pass filter.");
        CONFIG("midline_start_with_head", false, "If enabled, the midline is going to be estimated starting at the head instead of the tail.");
        CONFIG("midline_invert", false, "If enabled, all midlines will be inverted (tail/head swapped).");
        CONFIG("peak_mode", peak_mode_t::pointy, "This determines whether the tail of an individual should be expected to be pointy or broad.");
        CONFIG("manual_matches", std::map<Frame_t, std::map<track::Idx_t, pv::bid>>{ }, "A map of manually defined matches (also updated by GUI menu for assigning manual identities). `{{frame: {fish0: blob2, fish1: blob0}}, ...}`");
        CONFIG("manual_splits", std::map<Frame_t, std::set<pv::bid>>{}, "This map contains `{frame: [blobid1,blobid2,...]}` where frame and blobid are integers. When this is read during tracking for a frame, the tracker will attempt to force-split the given blob ids.");
        track::BdxIgnoreList ignore_bdx_example = track::BdxIgnoreList::fromStr("[{10:[2],11:[3]},{10:[5],12:[7]}]");
        CONFIG("track_ignore_bdx", track::BdxIgnoreList{}, "This is a list of maps of frame -> [bdx0, bdx1, ...] of blob ids that are specifically set to be ignored in the given frame. Can be reached using the GUI by clicking on a blob in raw mode.", PUBLIC, {std::move(ignore_bdx_example)});
        
        using namespace track;
        detect::AnnotationMap annotation_example = detect::AnnotationMap::fromStr("{100:[[0,1,[[100,120],[200,300],[350,400]]]],101:[[0,5,[]]]}");
        CONFIG("track_detect_annotations", detect::AnnotationMap{}, "This is a map of `{frame:[[clid,type,[points...]],...]}` containing detect annotations that can be exported per frame. Geometric annotations can be added in the graphical user interface by CMD+clicking on the video and selecting 'add annotation'. Type IDs are 0=BOX, 1=POSE, 2=SEGMENTATION, 3=OBB, 4=POINT, and 5=EMPTY. EMPTY marks the entire frame as explicitly empty, has no points, and ignores clid. Object annotations take precedence over EMPTY on the same frame. Explicit empty frames export their full image with an empty YOLO label file or no COCO object annotations.", PUBLIC, {std::move(annotation_example)});
        CONFIG("annotation_mask_point_limit", uint16_t(150), "When converting a mask/segmentation from a detection to an annotation inside the graphical interface, this limits the number of points (and thus reduces the detail) of the resulting annotation. Zero means no limit. This can make the graphical interface less responsive and annotations unnecessarily detailed.");
        CONFIG("annotation_export_output_path", std::optional<file::Path>{}, "If set, this will be the default output path for exporting annotation datasets.");
        
        FrameTags tags{
            {123_f, std::set<FrameTag>{FrameTag("blue"), FrameTag("green")}}
        };
        CONFIG("track_frame_tags", track::FrameTags{}, "This is a map of `{frame:[tag1,...],frame2:...}` ", PUBLIC, {std::move(tags)});
        
        CONFIG("match_mode", matching_mode_t::automatic, "Changes the default algorithm to be used for matching blobs in one frame with blobs in the next frame. The accurate algorithm performs best, but also scales less well for more individuals than the approximate one. However, if it is too slow (temporarily) in a few frames, the program falls back to using the approximate one that doesnt slow down.");
        CONFIG("match_min_probability", float(0.1), "The probability below which a possible connection between blob and identity is considered too low. The probability depends largely upon settings like `track_max_speed`.");
        CONFIG("match_topk", std::optional<uint8_t>(), "If not null, the matching algorithm will consider only the top k elements with the highest probability.", PUBLIC, {std::optional<uint8_t>{5}});
        CONFIG("track_do_history_split", true, "Uses established individual histories to estimate how many individuals overlap in a blob and split it accordingly. Disable this to prevent automatic history-based splitting.");
        CONFIG("track_history_split_threshold", Frame_t(), "Histories shorter than this number of consecutive frames are ignored when deciding how many individuals an overlapping blob should contain. If unset, all available histories may contribute. Essentially means that objects have to be detected for at least `N` frames consecutively to be considered a real object.");
        CONFIG("tracklet_punish_speeding", true, "Sometimes individuals might be assigned to blobs that are far away from the previous position. This could indicate wrong assignments, but not necessarily. If this variable is set to true, tracklets will end whenever high speeds are reached, just to be on the safe side. For scenarios with lots of individuals (and no recognition) this might spam yellow bars in the timeline and may be disabled.");
        CONFIG("track_consistent_categories", false, "Utilise categories (if present) when tracking. This may break trajectories in places with imperfect categorization, but only applies once categories have been applied.");
        CONFIG("track_max_individuals", uint32_t(1024), "The maximal number of individual that are assigned at the same time (infinite if set to zero). If the given number is below the actual number of individual, then only a (random) subset of individual are assigned and a warning is shown.");
        const SizeFilters size_filter_example({Ranged(0.1, 1.0)});
        CONFIG("detect_size_filter", SizeFilters(), "During video conversion, detections whose effective area (`num_pixels * cm_per_pixel^2`) falls outside this range are discarded and are not stored in the PV file. If empty, no detections are filtered by size. Reconversion is required to recover detections rejected here.", PUBLIC, {size_filter_example});
        CONFIG("track_size_filter", SizeFilters(), "During tracking, a blobs effective area is `num_pixels * cm_per_pixel^2`. Objects below the lower bound are recognized as noise; blobs above the upper bound are candidates for splitting. Press `D` to inspect blobs in RAW view, where filtered blob labels show the rejection reason in brackets.", PUBLIC, {size_filter_example});
        CONFIG("blob_split_max_shrink", float(0.2), "The minimum percentage of the starting blob size (after thresholding), that a blob is allowed to be reduced to during splitting. If this value is set too low, the program might start recognizing parts of individual as other individual too quickly.");
        CONFIG("blob_split_global_shrink_limit", float(0.2), "The minimum percentage of the minimum in `track_size_filter`, that a blob is allowed to be reduced to during splitting. If this value is set too low, the program might start recognizing parts of individual as other individual too quickly.");
        CONFIG("blob_split_algorithm", blob_split_algorithm_t::threshold, "The default splitting algorithm used to split objects that are too close together.");
        
        CONFIG("output_visual_fields", false, "Export visual fields for all individuals upon saving.");
        CONFIG("visual_field_shapes", ShapeList{}, "A list of shapes that should be handled as view-blocking in visual field calculations. Each shape is a list of `[x,y]` points in image pixels. For example, `[[[100,100],[200,100],[200,200],[100,200]],[[300,100],[400,100],[350,200]]]` defines a rectangle and a triangle. Keep the outer list even when specifying only one shape.", PUBLIC, {ShapeList{{
            {Vec2(100,100), Vec2(200,100), Vec2(200,200), Vec2(100,200)},
            {Vec2(300,100), Vec2(400,100), Vec2(350,200)}
        }}});
        CONFIG("visual_field_eye_offset", float(0.15), "A percentage telling the program how much the eye positions are offset from the start of the midline.");
        CONFIG("visual_field_eye_separation", float(60), "Degrees of separation between the eye and looking straight ahead. Results in the eye looking towards head.angle +- `visual_field_eye_separation`.");
        CONFIG("visual_field_history_smoothing", uint8_t(0), "The maximum number of previous values (and look-back in frames) to take into account when smoothing visual field orientations. If greater than 0, visual fields will use smoothed previous eye positions to determine the optimal current eye position. This is usually only necessary when postures are somewhat noisy to a degree that makes visual fields unreliable.");
        
        CONFIG("auto_minmax_size", false, "Program will try to find minimum / maximum size of the individuals automatically for the current `cm_per_pixel` setting. Can only be passed as an argument upon startup. The calculation is based on the median blob size in the video and assumes a relatively low level of noise.", STARTUP);
        CONFIG("auto_number_individuals", false, "Program will automatically try to find the number of individuals (with sizes given in `track_size_filter`) and set `track_max_individuals` to that value.");
        
        CONFIG("track_speed_decay", float(1.0), "The amount the expected speed is reduced over time when an individual is lost. When individuals collide, depending on the expected behavior for the given species, one should choose different values for this variable. If the individuals usually stop when they collide, this should be set to 1. If the individuals are expected to move over one another, the value should be set to `0.7 > value > 0`.");
        CONFIG("track_max_speed", Float2_t(0), "The maximum speed an individual can have (=> the maximum distance an individual can travel within one second) in cm/s. Exceeding this distance limit can prevent assignment or end a tracklet. Conversion uses `speed(px/s) * cm_per_pixel(cm/px) -> cm/s`. Changing `cm_per_pixel` directly influences what this value means (and is thus normally auto-adjusted in the graphical interface).");
        CONFIG("posture_direction_smoothing", uint16_t(0), "Enables or disables smoothing of the posture orientation based on previous frames (not good for fast turns).");
        CONFIG("track_threshold", int(0), "Constant used in background subtraction. Pixels with grey values above this threshold will be interpreted as potential individuals, while pixels below this threshold will be ignored. The base parameter default is 0; when a new background-subtraction configuration is initialized, TRex uses a default of 15.");
        CONFIG("threshold_ratio_range", Rangef(0.5, 1.0), "If `track_threshold_2` is not equal to zero, this ratio will be multiplied by the number of pixels present before the second threshold. If the resulting size falls within the given range, the blob is deemed okay.");
        CONFIG("track_threshold_2", int(0), "If not zero, a second threshold will be applied to all objects after they have been deemed do be theoretically large enough. Then they are compared to #before_pixels * `threshold_ratio_range` to see how much they have been shrunk).");
        CONFIG("track_posture_threshold", int(0), "Same as `track_threshold`, but for posture estimation.");
        CONFIG("track_threshold_is_absolute", true, "If enabled, tracking uses absolute pixel differences and disregards any pixel |p| < `track_threshold`. Otherwise, tracking uses signed differences (p < `track_threshold`). This is the tracking-stage equivalent of `detect_threshold_is_absolute`.");
        CONFIG("track_time_probability_enabled", bool(true), "If enabled, the tracker incorporates elapsed time into matching probabilities.");
        CONFIG("track_max_reassign_time", float(0.5), "Distance in time (seconds) where the matcher will stop trying to reassign an individual based on previous position. After this time runs out, depending on the settings, the tracker will try to find it based on other criteria, or generate a new individual.");
        
        CONFIG("gui_highlight_categories", false, "If enabled, categories (if applied in the video) will be highlighted in the tracking view.");
        CONFIG("categories_ordered", std::vector<std::string>{}, "Ordered list of names of categories that are used in categorization (classification of types of individuals).");
        CONFIG("categories_train_min_tracklet_length", uint32_t(50), "Minimum number of images for a sample to be considered relevant for training categorization. Will default to 50, meaning all tracklets longer than that will be presented for training.");
        CONFIG("categories_apply_min_tracklet_length", uint32_t(0), "Minimum number of images for a sample to be considered relevant when applying the categorization. This defaults to 0, meaning all samples are valid. If set to anything higher, only tracklets with more than N frames will be processed.");
        CONFIG("tracklet_max_length", float(0), "If set to something bigger than zero, this represents the maximum number of seconds that a tracklet can be.");
        
        CONFIG("track_only_segmentations", false, "If this is enabled, only segmentation results will be tracked - this avoids double tracking of bounding boxes and segmentation masks.");
        CONFIG("track_only_categories", std::vector<std::string>{}, "If this is a non-empty list, only objects that have previously been assigned one of the correct categories will be tracked. Note that this also affects anything below `categories_apply_min_tracklet_length` length (e.g. noise particles or short tracklets).");
        CONFIG("track_only_classes", std::vector<std::string>{}, "If this is a non-empty list, only objects that have any of the given labels (assigned by a ML network during video conversion) will be tracked.");
        CONFIG("track_conf_threshold", 0.1_F, "During tracking, detections with confidence levels below the given fraction (0-1) for labels (assigned by an ML network during video conversion) will be discarded. These objects will not be assigned to any individual.");
        
        CONFIG("web_time_threshold", float(0.050), "Minimum interval in seconds between responses from the web interface.");
        
        CONFIG("correct_illegal_lines", false, "In older versions of the software, blobs can be constructed in 'illegal' ways, meaning the lines might be overlapping. If the software is printing warnings about it, this should probably be enabled (makes it slower).");
        
        auto output_fields = std::vector<std::pair<std::string, std::vector<std::string>>>
        {
            {"X", {"RAW", "WCENTROID"}},
            {"Y", {"RAW", "WCENTROID"}},
            {"X", {"RAW", "HEAD"}},
            {"Y", {"RAW", "HEAD"}},
            {"VX", {"RAW", "HEAD"}},
            {"VY", {"RAW", "HEAD"}},
            {"AX", {"RAW", "HEAD"}},
            {"AY", {"RAW", "HEAD"}},
            {"ANGLE", {"RAW"}},
            {"ANGULAR_V", {"RAW"}},
            {"ANGULAR_A", {"RAW"}},
            {"MIDLINE_OFFSET", {"RAW"}},
            {"normalized_midline", {"RAW"}},
            {"midline_length", {"RAW"}},
            {"midline_x", {"RAW"}},
            {"midline_y", {"RAW"}},
            {"midline_segment_length", {"RAW"}},
            {"SPEED", {"RAW", "WCENTROID"}},
            //{"SPEED", {"SMOOTH", "WCENTROID"}},
            {"SPEED", {"RAW", "PCENTROID"}},
            //{"SPEED", {"SMOOTH", "PCENTROID"}},
            {"SPEED", {"RAW", "HEAD"}},
            //{"SPEED", {"SMOOTH", "HEAD"}},
            //{"NEIGHBOR_DISTANCE", {"RAW"}},
            {"BORDER_DISTANCE", {"PCENTROID"}},
            {"time", {}},{"timestamp", {}},
            {"frame", {}},
            {"missing", {}},
            {"num_pixels", {}},
            {"ACCELERATION", {"RAW", "PCENTROID"}},
            //{"ACCELERATION", {"SMOOTH", "PCENTROID"}},
            {"ACCELERATION", {"RAW", "WCENTROID"}},
            {"visual_identification_p", {"RAW"}}
        };
        
        auto output_annotations = std::map<std::string, std::string>
        {
            {"X", "cm"}, {"Y", "cm"},
            {"VX", "cm/s"},{"VY", "cm/s"},
            {"SPEED", "cm/s"},{"SPEED_SMOOTH", "cm/s"},{"SPEED_OLD", "cm/s"},
            {"ACCELERATION", "cm/s2"}, {"ACCELERATION_SMOOTH", "cm/s2"},
            {"ORIENTATION", "rad"},
            {"BORDER_DISTANCE", "cm"},
            {"NEIGHBOR_DISTANCE", "cm"},
            {"global", "px"}
        };
        
        auto output_default_options = default_options_type
        {
            {"NEIGHBOR_DISTANCE", {"/10"}},
            {"DOT_V", {"/10"}},
            {"L_V", {"/10"}},
            {"v_direction", {"/10"}},
            {"event_acceleration", {"/10"}},
            {"SPEED", {"/10"}},
            {"ANGULAR_V", {"/10", "CENTROID"}},
            {"ANGULAR_A", {"/1000", "CENTROID"}},
            {"ACCELERATION", {"/15", "CENTROID"}},
            {"NEIGHBOR_VECTOR_T", {"/1"}},
            {"X", {"/100"}},
            {"Y", {"/100"}},
            {"tailbeat_threshold", {"pm"}},
            {"tailbeat_peak", {"pm"}},
            {"threshold_reached", {"POINTS"}},
            {"midline_length", {"/15"}},
            {"amplitude", {"/100"}},
            {"outline_size", {"/100"}},
            {"global", {"/10"}}
        };
        
        CONFIG("task", TRexTask_t::none, "The task selected by the user upon startup. This is used to determine which GUI mode to start in.", STARTUP);
        //CONFIG("load", false, "If set to true, the application will attempt to load results for the given pv file. If it does not exist then the application will proceed as usual.", LOAD);
        CONFIG("auto_quit", false, "If set to true, the application will automatically save all results and export CSV files and quit, after the analysis is complete."); // save and quit after analysis is done
        CONFIG("auto_apply", false, "If set to true, the application will automatically apply the network with existing weights once the analysis is done. It will then automatically correct and reanalyse the video.");
        CONFIG("auto_categorize", false, "If set to true, the program will try to load <video>_categories.npz from the `output_dir`. If successful, then categories will be computed according to the current categories_ settings. Combine this with the `auto_quit` parameter to automatically save and quit afterwards. If weights cannot be loaded, the app crashes.");
        CONFIG("auto_tags", false, "If set to true, the application will automatically apply available tag information once the results file has been loaded. It will then automatically correct potential tracking mistakes based on this information.");
        CONFIG("auto_tags_on_startup", false, "Used internally by the software.", SYSTEM);
        CONFIG("auto_no_memory_stats", true, "If set to true, no memory statistics will be saved on auto_quit.");
        CONFIG("auto_no_results", false, "If set to true, the auto_quit option will NOT save a .results file along with the NPZ (or CSV) files. This saves time and space, but also means that the tracked portion cannot be loaded via -load afterwards. Useful, if you only want to analyse the resulting data and never look at the tracked video again.");
        CONFIG("auto_no_tracking_data", false, "If set to true, the auto_quit option will NOT save any `output_fields` tracking data - just the posture data (if enabled) and the results file (if not disabled). This saves time and space if that is a need.");
        CONFIG("auto_no_outputs", false, "If set to true, no data will be exported upon `auto_quit`. Not even a .settings file will be saved.");
        CONFIG("auto_train", false, "If set to true, the application will automatically train the recognition network with the best track tracklet and apply it to the video.");
        CONFIG("auto_train_on_startup", false, "This is a parameter that is used by the system to determine whether `auto_train` was set on startup, and thus also whether a failure of `auto_train` should result in a crash (return code != 0).", SYSTEM);
        CONFIG("analysis_range", Range<long_t>(-1, -1), "Sets start and end of the analysed frames.");
        CONFIG("output_min_frames", uint16_t(1), "Filters all individual with less than N frames when exporting. Individuals with fewer than N frames will also be hidden in the GUI unless `gui_show_inactive_individuals` is enabled (default).");
        CONFIG("output_interpolate_positions", bool(false), "If turned on this function will linearly interpolate X/Y, and SPEED values, for all frames in which an individual is missing.");
        CONFIG("output_prefix", file::RelativePath{}, "Optional relative subdirectory for output files under `output_dir`, for example `session` or `site/session`. The output directory defaults to the folder containing the source video.", INIT);
        CONFIG("output_auto_pose", true, "Automatically adds pose coordinate (X/Y) and visibility (V) fields to `output_fields` based on what the keypoint model reports. Generated fields use `poseX_<name>`, `poseY_<name>`, and `poseV_<name>` for named keypoints, or `poseX0`, `poseY0`, and `poseV0` for an unnamed keypoint at index 0 (and similarly for other indices). Set this to false to disable automatic field generation; fields can still be added manually.");
        CONFIG("output_auto_detection_fields", true, "If set to true then this will automatically add fields like `detection_p` to the output files saved by TRex. You can also set this to false and add them manually if you like.");
        CONFIG("output_fields", output_fields, "The functions that will be exported when saving to CSV or NPZ, or shown in the graph. `[['X',[option], ...]]` Exact duplicate field, modifier, and calculation selections are used once; modifier order does not make an otherwise identical selection distinct. CSV always contains exactly one leading `frame` column, regardless of whether `frame` is listed here. NPZ contains one `frame` array when it is configured.");
        CONFIG("tracklet_force_normal_color", true, "If set to true (default) then all images are saved as they appear in the original video. Otherwise, all images are exported according to the individual image settings (as seen in the image settings when an individual is selected) - in which case the background may have been subtracted from the original image and a threshold may have been applied (if `track_threshold` > 0 and `track_background_subtraction` is true).");
        CONFIG("tracklet_max_images", uint16_t(0), "This limits the maximum number of images that are being exported per tracklet given that `output_tracklet_images` is true. If the number is 0 (default), then every image will be exported. Otherwise, only a uniformly sampled subset of N images will be exported.");
        CONFIG("tracklet_normalize", true, "If enabled, all exported tracklet images are normalized according to the `individual_image_normalization` and padded / shrunk to `individual_image_size` (they appear as they do in the image preview when selecting an individual in the GUI).");
        CONFIG("output_tracklet_images", false, "If set to true, the program will output one median image per tracklet (time-series segment) and save it alongside the npz/csv files (inside `<filename>_tracklet_images.npz`). It will also output (if `tracklet_max_images` is 0) all images of each tracklet in a separate npz files named `<filename>_tracklet_images_single_*.npz`.");
        CONFIG("output_csv_decimals", uint8_t(2), "Maximum number of decimal places that is written into CSV files (a text-based format for storing data). A value of 0 results in integer values.");
        CONFIG("output_invalid_value", output_invalid_t::inf, "Determines, what is exported in cases where the individual was not found (or a certain value could not be calculated). For example, if an individual is found but posture could not successfully be generated, then all posture-based values (e.g. `midline_length`) default to the value specified here. By default (and for historic reasons), any invalid value is marked by 'inf'.");
        CONFIG("output_format", output_format_t::npz, "When pressing the S(ave) button or using `auto_quit`, this setting allows to switch between CSV and NPZ output. NPZ files are recommended and will be used by default - some functionality (such as visual fields, posture data, etc.) will remain in NPZ format due to technical constraints.");
        CONFIG("output_heatmaps", false, "When set to true, heatmaps are going to be saved to a separate file, or set of files '_p*' - with all the settings in heatmap_* applied.");
        CONFIG("output_statistics", false, "Save an NPZ file containing an array with shape Nx16 and contents [`adding_seconds`, `combined_posture_seconds`, `number_fish`, `loading_seconds`, `posture_seconds`, `match_number_fish`, `match_number_blob`, `match_number_edges`, `match_stack_objects`, `match_max_edges_per_blob`, `match_max_edges_per_fish`, `match_mean_edges_per_blob`, `match_mean_edges_per_fish`, `match_improvements_made`, `match_leafs_visited`, `method_used`] and an 1D-array containing all frame numbers. If set to true, a file called '`output_dir`/`fish_data_dir`/`<filename>_statistics.npz`' will be created. This will not output anything interesting, if the data was loaded instead of analysed.");
        CONFIG("output_posture_data", false, "Save posture data npz file along with the usual NPZ/CSV files containing positions and such. If set to true, a file called '`output_dir`/`fish_data_dir`/`<filename>_posture_fishXXX.npz`' will be created for each individual XXX.");
        CONFIG("output_recognition_data", false, "Save recognition / probability data npz file along with the usual NPZ/CSV files containing positions and such. If set to true, a file called '`output_dir`/`fish_data_dir`/`<filename>_recognition_fishXXX.npz`' will be created for each individual XXX.");
        CONFIG("output_normalize_midline_data", false, "If enabled: save a normalized version of the midline data saved whenever `output_posture_data` is set to true. Normalized means that the position of the midline points is normalized across frames (or the distance between head and point n in the midline array).");
        CONFIG("output_centered", false, "If set to true, the origin of all X and Y coordinates is going to be set to the center of the video. Using this overrides `output_origin`.");
        CONFIG("output_origin", Vec2(0), "When exporting the data, positions will be relative to this point - unless `output_centered` is set, which takes precedence.");
        CONFIG("output_default_options", output_default_options, "Default scaling and smoothing options for output functions, which are applied to functions in `output_fields` during export.");
        CONFIG("output_annotations", output_annotations, "Units (as a string) of output functions to be annotated in various places like graphs.");
        CONFIG("output_frame_window", uint32_t(100), "Half-window size (in frames) used for per-selection graph/output context around the current frame.");
        CONFIG("smooth_window", uint32_t(2), "Smoothing window used for exported data with the #smooth tag.");
        
        CONFIG("tags_path", file::Path(""), "If this path is set, the program will try to find tags and save them at the specified location.");
        CONFIG("tags_image_size", Size2(32, 32), "The image size that tag images are normalized to.");
        CONFIG("tags_dont_track", true, "If true, disables the tracking of tags as objects in TRex. This means that tags are not displayed like other objects and are instead only used as additional 'information' to correct tracks. However, if you enabled `tags_saved_only` in TGrabs, setting this parameter to true will make your TRex look quite empty.");
        //CONFIG("correct_luminance", true, "", STARTUP);
        
        CONFIG("grid_points", std::vector<Vec2>{}, "Whenever there is an identification network loaded and this array contains more than one point `[[x0,y0],[x1,y1],...]`, then the network will only be applied to blobs within circles around these points. The size of these circles is half of the average distance between the points.");
        CONFIG("grid_points_scaling", float(0.8), "Scaling applied to the average distance between the points in order to shrink or increase the size of the circles for recognition (see `grid_points`).");
        CONFIG("accumulation_tracklet_add_factor", 1.5_F, "This factor will be multiplied with the probability that would be pure chance, during the decision whether a tracklet is to be added or not. The default value of 1.5 suggests that the minimum probability for each identity has to be 1.5 times chance (e.g. 0.5 in the case of two individuals).");
        CONFIG("recognition_save_progress_images", false, "If set to true, an image will be saved for all training epochs, documenting the uniqueness in each step.");
        //CONFIG("recognition_shapes", std::vector<std::vector<Vec2>>(), "If `recognition_border` is set to 'shapes', then the identification network will only be applied to blobs within the convex shapes specified here.");
        //CONFIG("recognition_border", track::recognition_border_t::none, "This defines the type of border that is used in all automatic recognition routines. Depending on the type set here, you might need to set other parameters as well (e.g. `recognition_shapes`). In general, this defines whether an image of an individual is usable for automatic recognition. If it is inside the defined border, then it will be passed on to the recognition network - if not, then it wont.");
        CONFIG("debug_recognition_output_all_methods", false, "If set to true, a complete training will attempt to output all images for each identity with all available normalization methods.");
        //CONFIG("recognition_border_shrink_percent", float(0.3), "The amount by which the recognition border is shrunk after generating it (roughly and depends on the method).");
        //CONFIG("recognition_border_size_rescale", float(0.5), "The amount that blob sizes for calculating the heatmap are allowed to go below or above values specified in `track_size_filter` (e.g. 0.5 means that the sizes can range between `track_size_filter.min * (1 - 0.5)` and `track_size_filter.max * (1 + 0.5)`).");
        //CONFIG("recognition_smooth_amount", uint16_t(200), "If `recognition_border` is 'outline', this is the amount that the `recognition_border` is smoothed (similar to `outline_smooth_samples`), where larger numbers will smooth more.");
        //CONFIG("recognition_coeff", uint16_t(50), "If `recognition_border` is 'outline', this is the number of coefficients to use when smoothing the `recognition_border`.");
        CONFIG("individual_image_normalization", individual_image_normalization_t::posture, "This enables or disable normalizing the images before training. If set to `none`, the images will be sent to the GPU raw - they will only be cropped out. Otherwise they will be normalized based on head orientation (posture) or the main axis calculated using `image moments`.");
        CONFIG("pose_midline_indexes", track::PoseMidlineIndexes{.indexes = {}}, "This is an array of joint indexes (in the order as predicted by a YOLO-pose model), which are used to determine the joints making up the midline of an object. The first index is the head, the last the tail. This is used to generate a posture when using YOLO-pose models with `calculate_posture` enabled.");
        CONFIG("individual_image_size", Size2(80, 80), "Size of each image generated for network training.");
        CONFIG("individual_image_scale", std::optional<double>{1.0}, "Scaling applied to the images before passing them to the network. If set to null, the contents will be resized to fill the frame.");
        CONFIG("visual_identification_model_path", std::optional<file::Path>{}, "If this is set to a path, visual identification 'load weights' or 'apply' will try to load this path first if it exists. Accepts exported .pt2 models and legacy .pth or .pt checkpoints. This way you can facilitate transfer learning (taking a model file from one video and applying it to a different video of the same individuals).", PUBLIC, {std::optional<file::Path>{file::Path("models/visual_identification_weights_model.pt2")}});
        CONFIG("visual_identification_save_images", false, "If set to true, the program will save the images used for a successful training of the visual identification to `output_dir`.");
        CONFIG("visual_identification_version", visual_identification_version_t::v118_3, "Newer versions of TRex sometimes change the network layout for (e.g.) visual identification, which will make them incompatible with older trained models. This parameter allows you to change the expected version back, to ensure backwards compatibility. It also features many public network layouts available from the Keras package. In case training results do not match expectations, please first check the quality of your trajectories before trying out different network layouts.");
        CONFIG("accumulation_enable", true, "Enables or disables the idtrackerai-esque accumulation protocol cascade. It is usually a good thing to enable this (especially in more complicated videos), but can be disabled as a fallback (e.g. if computation time is a major constraint).");
        CONFIG("accumulation_sufficient_uniqueness", float(0), "If changed (from 0), the ratio given here will be the acceptable uniqueness for the video - which will stop accumulation if reached.");
        CONFIG("auto_train_dont_apply", false, "If set to true, setting `auto_train` will only train and not apply the trained network.");
        CONFIG("accumulation_enable_final_step", true, "If enabled, the network will be trained on all the validation + training data accumulated, as a last step of the accumulation protocol cascade. This is intentional overfitting.");
        CONFIG("gpu_learning_rate", float(0.0001f), "Learning rate for training a recognition network.");
        CONFIG("gpu_max_epochs", uchar(150), "Maximum number of epochs for training a recognition network (0 means infinite).");
        CONFIG("gpu_verbosity", gpu_verbosity_t::full, "Determines the nature of the output on the command-line during training. This does not change any behaviour in the graphical interface.");
        CONFIG("gpu_torch_device", gpu_torch_device_t::automatic, "If specified, indicate something like 'cuda:0' to use the first cuda device when doing machine learning using pytorch (e.g. TRexA). Other options can be looked up at `https://pytorch.org/docs/stable/generated/torch.cuda.device.html#torch.cuda.device`.");
        CONFIG("gpu_torch_device_index", int(-1), "Index of the GPU used by torch (or -1 for automatic selection).");
        CONFIG("gpu_torch_no_fixes", true, "Disable the fix for PyTorch on MPS devices that will automatically switch to CPU specifically for Ultralytics segmentation models.");
        
        static_assert(cmn::settings::optional_has_docs<track::detect::ObjectDetectionType_t>);
        CONFIG("detect_type", track::detect::ObjectDetectionType_t{}, "The method used to separate background from foreground when converting videos.", AccessLevelType::INIT, {track::detect::ObjectDetectionType_t{track::detect::ObjectDetectionType::yolo}});
        CONFIG("outline_compression", float(0.f), "Applies a *lossy* compression to the outlines generated by segmentation models. Walking around the outline, it removes line segments that do not introduce any noticable change in direction. The factor specified here controls how much proportional difference in radians/angle is allowed. The value isnt in real radians, as the true downsampling depends on the size of the object (smaller objects = smaller differences allowed).");
        CONFIG("detect_format", track::detect::ObjectDetectionFormat::none, "The type of data returned by the `detect_model`, which can be an instance segmentation", AccessLevelType::INIT);
        CONFIG("detect_keypoint_format", track::detect::KeypointFormat{}, "When a keypoint (pose) type model is loaded, this variable will be set to [n_points,n_dims].", AccessLevelType::INIT, {track::detect::KeypointFormat{.n_points = 17, .n_dims = 2}});
        CONFIG("detect_keypoint_names", track::detect::KeypointNames{}, "A map from keypoint indices to names for the given model.", AccessLevelType::INIT, {track::detect::KeypointNames{.names = std::map<size_t, std::string>{{0,"nose"},{1, "left_eye"}, {2,"right_eye"}, {3,"left_ear"}, {4,"right_ear"}}}});
        CONFIG("detect_pose_bbx", detect_pose_bbx_t::keypoints, "Pose tile duplicate matching mode. `yolo` uses model-box overlap only; `keypoints` additionally requires common joints to satisfy `detect_tile_pose_match_distance`.");
        CONFIG("detect_point_radii", std::map<int, float>{}, "An array of radii for a given point class in a POLO network.", PUBLIC, {std::map<int, float>{{0, 3.f}, {1, 2.5f}}});
        CONFIG("detect_batch_size", uchar(1), "The batching size for object detection.");
        CONFIG("detect_tile_image", uchar(0), "Legacy tile multiplier for TRex-owned SAHI-style detection. If > 1, this will tile the input image into that many multiples of `detect_resolution`. Retained for backwards compatibility; prefer `detect_tile_target_width`.");
        CONFIG("detect_tile_target_width", uint16_t(0), "Width and height of each square detector tile in pixels. TRex chooses how many tiles are needed to cover the frame. Set this to 0 to use `detect_tile_image`, or to disable tiling when `detect_tile_image` is also disabled. If the frame is shorter than a tile on one axis, that axis is padded. If the entire frame is smaller than one tile, the frame is resized to the tile size.");
        CONFIG("detect_tile_overlap", float(0.f), "Relative overlap (0-0.95) between adjacent detector tiles. Exactly 0 disables all TRex-owned SAHI-style cross-tile filtering and fusion while retaining tiling.");
        CONFIG("detect_tile_merge_iou", Float2_t(0.55f), "Mode-native overlap threshold for same-class predictions from different overlapping tiles. Lower values merge more aggressively.");
        CONFIG("detect_tile_merge_containment", Float2_t(0.5f), "Intersection-over-smaller-area fallback threshold for same-class predictions from different overlapping tiles. Lower values merge more aggressively.");
        CONFIG("detect_tile_pose_match_distance", Float2_t(0.5f), "Maximum median common-joint distance, normalized by the smaller model-box diagonal, when `detect_pose_bbx=keypoints`.");
        CONFIG("detect_mask_postprocess_mode", MaskPostprocessMode::merge_masks, "Optional same-class mask-overlap handling after tile aggregation. `none` preserves the rows, `greedy_nms` suppresses eligible overlapping masks, and `merge_masks` unions transitively overlapping masks.");
        CONFIG("detect_mask_postprocess_iou", Float2_t(0.5f), "Mask intersection-over-union threshold used to associate same-class predictions during the optional mask postprocess pass. Lower values associate masks more aggressively.");
        CONFIG("detect_mask_postprocess_containment", std::optional<Float2_t>{}, "Optional intersection-over-smaller-mask-area threshold used alongside `detect_mask_postprocess_iou`. Unset disables containment-based association.");
        CONFIG("yolo_instance_mask_closing", uint8_t(0), "Closing radius, in mask pixels, applied to each binarized YOLO instance mask before cropping. The closing kernel size is `2 * radius + 1`; zero disables closing. When `yolo_instance_mask_expand` is enabled, crop bounds are calculated from the closed mask so added positive pixels are retained.");
        CONFIG("yolo_instance_mask_expand", false, "Expand each YOLO instance masks bounding box to enclose all positive mask pixels before cropping. This changes the crop bounds, not the mask pixels. Expanded predictions may overlap; setting `detect_mask_postprocess_mode` to `merge_masks` can combine eligible same-class overlaps.");
        
        std::optional<track::detect::Sam3Prompts> example_prompts = track::detect::Sam3Prompts{{
            {Frame_t{}, track::detect::Sam3PromptList{track::detect::Sam3PromptPayload::fromStr("shark")}}
        }};
        CONFIG("detect_sam3_prompt", std::optional<track::detect::Sam3Prompts>{}, "Frame-indexed SAM3 prompt repository. C++ resolves this map into per-image prompt arrays before dispatching batches to the Python SAM3 adapter.", PUBLIC, {std::move(example_prompts)});
        CONFIG("detect_sam3_model", std::optional<file::Path>{}, "Optional SAM3 checkpoint for `detect_type=sam3`. Relative paths are resolved from the TRex launch directory. If unset or blank, TRex looks for sam3.pt in that directory, then in the Ultralytics weights directory. Obtain the checkpoint from Meta at https://huggingface.co/facebook/sam3.", PUBLIC);
        CONFIG("yolo_tracking_enabled", false, "If set to true, the program will try to use yolov8s internal tracking routine to improve results. This can be significantly slower and disables batching.");
        CONFIG("yolo_region_tracking_enabled", false, "If set to true, the program will try to use yolov8s internal tracking routine to improve results for region tracking. This can be significantly slower and disables batching.");
        CONFIG("detect_model", file::Path(), "The path to a .pt or .pth file that contains a supported PyTorch object detection model (such as YOLO or RF-DETR).");
        CONFIG("detect_precomputed_file", file::PathArray{}, "If `detect_type` is set to `precomputed`, this should point to a csv file (or npz files) containing the necessary tracking data for the given `source` video.");
        CONFIG("detect_only_classes", track::detect::PredictionFilter{}, "An array of class ids that you would like to detect (as returned from the model). If left empty, no class will be filtered out.", PUBLIC, {track::detect::PredictionFilter{.detect_only = {0, 1}, ._inverted_from = std::nullopt}});
        CONFIG("region_model", file::Path(), "The path to a .pt or .pth file that contains a supported PyTorch object detection model used for region proposal (at the moment only YOLO).");
        CONFIG("region_resolution", track::detect::DetectResolution{}, "The resolution of the region proposal network (`region_model`).", SYSTEM, {track::detect::DetectResolution{640, 640}});
        CONFIG("detect_resolution", track::detect::DetectResolution{}, "The input resolution of the object detection model (`detect_model`).", SYSTEM, {track::detect::DetectResolution{640, 640}});
        CONFIG("detect_requires_exact_input_size", false, "Whether C++ must prepare detector images at exactly `detect_resolution` rather than preserving the source aspect ratio. Set from loaded model metadata.", SYSTEM);
        CONFIG("detect_iou_threshold", std::optional<Float2_t>{0.5_F}, "Optional IoU threshold override for object detection / segmentation networks. If unset, TRex preserves the upstream models default postprocessing behaviour. If set, TRex forwards the IoU threshold explicitly and may disable end-to-end NMS-free inference so the override can affect the outcome.");
        CONFIG("detect_conf_threshold", Float2_t(0.1), "Confidence threshold (`0<=value<1`) for object detection / segmentation networks. Confidence is higher if the network is more *sure* about the object. Anything with a confidence level below `detect_conf_threshold` will not be considered an object and not saved to the PV file during conversion.");
        CONFIG("detect_keypoint_threshold", Float2_t(0.1), "Points below this confidence are marked hidden and excluded from pose matching and posture calculation. Their estimated coordinates are retained. Models without per-keypoint confidence use 1 for visible points and 0 for hidden points. Located points default to visible when the model supplies neither. `detect_conf_threshold` filters whole detections.");
        CONFIG("detect_try_optimize_model", true, "If enabled, loaded detection models may try their backend-specific high-performance inference optimization. Each model receives this value as `ModelConfig.try_optimize` and decides how to use it. Changing it requires reloading the model.");

        CONFIG("track_behavior_window", uchar(50), "A window (in frames) around any annotated localized behavior that will be exported alongside the actually labeled frame. Surrounding labels ranges might be merged.");
        CONFIG("track_behavior_window_step", uchar(0), "If 0 or 1, every frame of an individual is extracted and included in the exported dataset. Values > 1 will skip frames surrounding the labeled frame(s) in order to decrease dataset complexity.");

        CONFIG("gpu_min_iterations", uchar(100), "Minimum number of iterations per epoch for training a recognition network.");
        CONFIG("gpu_max_cache", float(2), "Size of the image cache (transferring to GPU) in GigaBytes when applying the network.");
        CONFIG("gpu_max_sample_gb", float(2), "Maximum size of per-individual sample images in GigaBytes. If the collected images are too many, they will be sub-sampled in regular intervals.");
        CONFIG("accumulation_max_tracklets", uint32_t(15), "If there are more than `accumulation_max_tracklets` global tracklets to be trained on, they will be filtered according to their quality until said limit is reached.");
        CONFIG("terminate_training", bool(false), "Setting this to true aborts the training in progress.");
        
        CONFIG("manually_approved", std::map<long_t,long_t>(), "A list of ranges of manually approved frames that may be used for generating training datasets, e.g. `{232:233,5555:5560}` where each of the numbers is a frame number. Meaning that frames 232-233 and 5555-5560 are manually set to be manually checked for any identity switches, and individual identities can be assumed to be consistent throughout these frames.");
        CONFIG("gui_focus_group", std::vector<track::Idx_t>(), "Focus on this group of individuals.");
        
        CONFIG("track_ignore", ShapeList{}, "If this is not empty, objects within the given rectangles or polygons (>= 3 points) `[[[x0,y0],[x1,y1], ...], ...]` will be ignored during tracking.", PUBLIC, {ShapeList{{
            {Vec2(100,100), Vec2(200,100), Vec2(200,200), Vec2(100,200)},
            {Vec2(300,100), Vec2(400,100), Vec2(350,200)}
        }}});
        CONFIG("track_include", ShapeList{}, "If this is not empty, objects within the given rectangles or polygons (>= 3 points) `[[[x0,y0],[x1,y1], ...], ...]` will be the only objects being tracked. (overwrites `track_ignore`)", PUBLIC, {ShapeList{{
            {Vec2(100,100), Vec2(200,100), Vec2(200,200), Vec2(100,200)},
            {Vec2(300,100), Vec2(400,100), Vec2(350,200)}
        }}});
        
        CONFIG("tracklet_punish_timedelta", true, "If enabled, a huge timestamp difference will end the current trajectory tracklet and will be displayed as a reason in the tracklet overview at the top of the selected individual info card.");
        CONFIG("track_trusted_probability", 0.25_F, "If the (purely kinematic-based) probability that is used to assign an individual to an object is smaller than this value, the current tracklet ends and a new one starts. Even if the individual may still be assigned to the object, TRex will be *unsure* and no longer assume that it is definitely the same individual.");
        CONFIG("huge_timestamp_seconds", 0.2, "Time delta threshold in seconds that is considered huge and can force tracklet splitting.");
        CONFIG("gui_foi_name", std::string(FOI::correcting), "If not empty, the gui will display the given FOI type in the timeline and allow to navigate between them via M/N.");
        CONFIG("gui_foi_types", std::set<std::string>{std::string(FOI::none)}, "A list of all the foi types registered.", SYSTEM);
        
        CONFIG("gui_connectivity_matrix", std::map<long_t, std::vector<float>>(), "Internally used to store the connectivity matrix.");
        
        CONFIG("webcam_index", uint8_t(0), "cv::VideoCapture index of the current webcam. If the program chooses the wrong webcam (`source` = webcam), increase this index until it finds the correct one.");
        CONFIG("cam_undistort", false, "If set to true, the recorded video image will be undistorted using `cam_undistort_vector` (1x5) and `cam_matrix` (3x3).");
        CONFIG("image_invert", false, "Inverts the image greyscale values before thresholding.");
        
        CONFIG("adaptive_threshold_scale", float(2), "Threshold value to be used for adaptive thresholding, if enabled.");
        CONFIG("use_adaptive_threshold", false, "Enables or disables adaptive thresholding (slower than normal threshold). Deals better with weird backgrounds.");
        CONFIG("dilation_size", int32_t(0), "If set to a value greater than zero, detected shapes will be inflated (and potentially merged). When set to a value smaller than zero, detected shapes will be shrunk (and potentially split).");
        CONFIG("use_closing", false, "Toggles the attempt to close weird blobs using dilation/erosion with `closing_size` sized filters.");
        CONFIG("closing_size", int(3), "Size of the dilation/erosion filters for if `use_closing` is enabled.");
        
        CONFIG("detect_threshold_is_absolute", true, "If enabled, uses absolute difference values and disregards any pixel |p| < `threshold` during conversion. Otherwise the equation is p < `threshold`, meaning that e.g. bright spots may not be considered trackable when dark spots would. Same as `track_threshold_is_absolute`, but during conversion instead of tracking.");
        
        std::vector<double> buffer {
        };

        std::vector<double> matrix = {
        };

        CONFIG("cam_undistort_vector", buffer, "");
        CONFIG("cam_matrix", matrix, "");

#if WITH_PYLON
        CONFIG("cam_serial_number", std::string(), "Serial number of a Basler camera you want to choose, if multiple are present.");
        CONFIG("basler_runtime_root", file::Path(), "Optional explicit runtime root for Basler pylon discovery. If empty, TRex searches environment, conda, and bundled paths at use time.");
#endif

#if WITH_FFMPEG
        CONFIG("ffmpeg_crf", uint32_t(20), "Quality for crf (see ffmpeg documentation) used when encoding as libx264.");
#endif

        CONFIG("color_channel", std::optional<uint8_t>(), "Index (0-2) of the color channel to be used during video conversion, if more than one channel is present in the video file. If set to null it will use the default conversion that OpenCV uses for cv::COLOR_BGRA2GRAY.");
        CONFIG("system_memory_limit", uint64_t(0), "Custom override of how many bytes of system RAM the program is allowed to fill. If `approximate_length_minutes` or `stop_after_minutes` are set, this might help to increase the resulting RAW video footage frame_rate.");

        CONFIG("approximate_length_minutes", uint32_t(0), "If available, please provide the approximate length of the video in minutes here, so that the encoding strategy can be chosen intelligently. If set to 0, infinity is assumed. This setting is overwritten by `stop_after_minutes`.");
        CONFIG("stop_after_minutes", uint32_t(0), "If set to a value above 0, the video will stop recording after X minutes of recording time.");

        CONFIG("detect_threshold", int(15), "Threshold to be applied to the input image to find blobs.");
        CONFIG("threshold_maximum", int(255), "");

        CONFIG("web_quality", int(75), "Quality for images transferred over the web interface (0-100).");
        CONFIG("save_raw_movie", false, "Saves a RAW movie (.mov) with a similar name in the same folder, while also recording to a PV file. This might reduce the maximum framerate slightly, but it gives you the best of both worlds.", INIT);
        CONFIG("save_raw_movie_path", file::Path(), "The path to the raw movie file. If empty, the same path as the PV file will be used (but as a .mov).", INIT);

        CONFIG("video_conversion_range", Range<long_t>(-1, -1), "This determines which part of the video will be converted. By default (`[-1,-1]`) the entire video will be converted. If set to a valid value (not -1), start and end values determine the range converted (each one can be valid independently of the other). Both bounds are inclusive when they fall within the source, so `[0,80]` converts 81 source frames.", INIT);

        CONFIG("video_source", std::string("webcam"), "Where the video is recorded from. Can be the name of a file, or one of the keywords ['basler', 'webcam', 'test_image'].", LOAD);
        CONFIG("test_image", std::string("checkerboard"), "Defines, which test image will be used if `video_source` is set to 'test_image'.", LOAD);

        CONFIG("video_reading_use_threads", true, "Use threads to read images from a video file.", STARTUP);

        CONFIG("image_adjust", false, "Converts the image to floating-point (temporarily) and performs f(x,y) * `image_contrast_increase` + `image_brightness_increase` plus, if enabled, squares the image (`image_square_brightness`).");
        CONFIG("image_square_brightness", false, "Squares the floating point input image after background subtraction. This brightens brighter parts of the image, and darkens darker regions.");
        CONFIG("image_contrast_increase", float(3), "Value that is multiplied to the preprocessed image before applying the threshold (see `image_adjust`). The neutral value is 1 here.");
        CONFIG("image_brightness_increase", float(0), "Value that is added to the preprocessed image before applying the threshold (see `image_adjust`). The neutral value is 0 here.");
        CONFIG("blur_difference", false, "Enables a special mode that will 1. truncate all difference values below threshold, 2. blur the remaining difference, 3. threshold again.");
        CONFIG("enable_difference", true, "Enables background subtraction. If disabled, `threshold` will be applied to the raw greyscale values instead of difference values.");

        CONFIG("correct_luminance", false, "Attempts to correct for badly lit backgrounds by evening out luminance across the background.", INIT);
        CONFIG("equalize_histogram", false, "Equalizes the histogram of the image before thresholding and background subtraction.");
        CONFIG("quit_after_average", false, "If set to true, this will terminate the program directly after generating (or loading) a background average image.", STARTUP);
        CONFIG("averaging_method", averaging_method_t::mean, "Determines the way in which the background samples are combined. The background generated in the process will be used to subtract background from foreground objects during conversion.");
        CONFIG("average_samples", uint32_t(25), "Number of samples taken to generate an average image. Usually fewer are necessary for `averaging_method`s max, and min.");
        CONFIG("reset_average", false, "If set to true, the average will be regenerated in the mode selected in `averaging_method`. You should set this to true when changing the averaging method. The generated average image will be saved to `average_<videoname>.png` in the same folder as the output video file.", STARTUP);
        CONFIG("solid_background_color", uchar(255), "A greyscale value in case `enable_difference` is set to false - TGrabs will automatically generate a background image with the given color.");
        CONFIG("cam_resolution", Size2(-1, -1), "Defines the dimensions of the camera image.", LOAD);
        CONFIG("cam_framerate", int(-1), "If set to anything else than 0, this will limit the basler camera framerate to the given fps value.", LOAD);
        CONFIG("cam_limit_exposure", int(5500), "Sets the cameras exposure time in micro seconds.");

        CONFIG("tags_model_path", file::Path("tag_recognition_network.h5"), "The pretrained model used to recognize QRcodes/tags according to `https://github.com/jgraving/pinpoint/blob/2d7f6803b38f52acb28facd12bd106754cad89bd/barcodes/old_barcodes_py2/4x4_4bit/master_list.pdf`. Path to a pretrained network .h5 file that takes 32x32px images of tags and returns a (N, 122) shaped tensor with 1-hot encoding.");

        CONFIG("tags_maximum_image_size", Size2(80,80), "Tags that are bigger than these pixel dimensions may be cropped off. All extracted tags are then pre-aligned to any of their sides, and normalized/scaled down or up to a 32x32 picture (to make life for the machine learning network easier).");
        CONFIG("tags_size_range", Range<double>(0.08,2), "The minimum and maximum area accepted as a (square) physical tag on the individuals.");
        CONFIG("tags_equalize_hist", false, "Apply a histogram equalization before applying a threshold. Mostly this should not be necessary due to using adaptive thresholds anyway.");
        CONFIG("tags_threshold", int(-5), "Threshold passed on to cv::adaptiveThreshold, lower numbers (below zero) are equivalent to higher thresholds / removing more of the pixels of objects and shrinking them. Positive numbers may invert the image/mask.");
        CONFIG("tags_save_predictions", false, "Save images of tags, sorted into folders labelled according to network predictions (i.e. 'tag 22') to '`output_dir` / `tags_` `filename` / `<individual>.<frame>` / `*`'. ");
        CONFIG("tags_num_sides", Range<int>(3,7), "The number of sides of the tag (e.g. should be 4 if it is a rectangle).");
        CONFIG("tags_approximation", 0.025f, "Higher values (up to 1.0) will lead to coarser approximation of the rectangle/tag shapes.");
        CONFIG("tags_enable", false, "(beta) If enabled, TGrabs will search for (black) square shapes with white insides (and other stuff inside them) - like QRCodes or similar tags. These can then be recognized using a pre-trained machine learning network (see `tags_recognize`), and/or exported to PNG files using `tags_save_predictions`.");
        CONFIG("tags_debug", false, "(beta) Enable debugging for tags.");
        CONFIG("tags_recognize", false, "(beta) Apply an existing machine learning network to turn images of tags into tag ids (numbers, e.g. 1-122). Be sure to set `tags_model_path` along-side this.");
        CONFIG("tags_saved_only", false, "(beta) If set to true, all objects other than the detected blobs are removed and will not be written to the output video file.");

        CONFIG("mask_path", Path(""), "Path to a video file containing a mask to be applied to the video while recording. Only works for conversions.", STARTUP);

        CONFIG("meta_write_these", std::vector<std::string>{
            "meta_species",
            "meta_age_days",
            "meta_conditions",
            "meta_misc",
            "cam_limit_exposure",
            "meta_real_width",
            "meta_source_path",
            "meta_cmd",
            "meta_build",
            "meta_conversion_time",
            "meta_video_scale",
            "meta_video_size",
            "detect_classes",
            "meta_encoding",
            "detect_skeleton",

            "frame_rate",
            "calculate_posture",
            "cam_undistort_vector",
            "cam_matrix",
            "cm_per_pixel",
            "track_size_filter",
            "track_threshold",
            "track_posture_threshold",
            "track_do_history_split",
            "track_max_individuals",
            "track_background_subtraction",
            "track_max_speed",
            "detect_model",
            "region_model",
            "detect_resolution",
            "region_resolution",
            "detect_batch_size",
            "detect_type",
            "detect_iou_threshold",
            "detect_conf_threshold",
            "detect_keypoint_format",
            "detect_keypoint_names",
            "video_conversion_range",
            "detect_threshold",
            "output_dir",
            "output_prefix",
            "filename"

        }, "The given settings values will be written to the video file.");

        CONFIG("closed_loop_enable", false, "When enabled, live tracking will be executed for every frame received. Frames will be sent to the 'closed_loop.py' script - see this script for more information. Allows the tracker to skip frames by default, in order to catch up to the video.");
        CONFIG("closed_loop_path", file::Path("closed_loop_beta.py"), "Set the path to a Python file to be used in closed_loop. Please also enable closed loop processing by setting `closed_loop_enable` to true.");
        CONFIG("grabber_force_settings", false, "If set to true, live tracking will always overwrite a settings file with `filename`.settings in the output folder.");

#if !CMN_WITH_IMGUI_INSTALLED
        config.values["nowindow"] = true;
#endif
        
        //config.set_print_by_default(old);
    }

    void make_ready_for_export(sprite::Map& config, const ExtendableVector& exclude) {
        if(not file::DataLocation::is_registered_for_arrays("project"))
            return; /// TODO: silent return for now, lets see if we need a throw here instead
        for(auto key : project_relative_keys) {
            if(exclude.contains(key))
                continue;
            if(config.has(key))
            {
                config[key] = file::DataLocation::parse("project", config.at(key).value<file::PathArray>());
            }
        }
    }

    std::string to_settings(const Config& config) {
        sprite::Map output;
        config.write_to(output);
        default_config::make_ready_for_export(output);
        
        std::stringstream ss;
        for (auto key : output.keys()) {
            auto value = output.at(key);
            
            if(contains(project_relative_keys, key)
               && file::DataLocation::is_registered_for_arrays("project"))
            {
                const auto stored = file::DataLocation::parse("project", value->value<file::PathArray>());
                ss << key << " = " << stored.toStr() << "\n";
            } else
                ss << key << " = " << value->valueString() << "\n";
        }
        return ss.str();
    }
    void Config::write_to(sprite::Map& other) const {
        for (auto& [key, value] : this->map) {
            value->copy_to(other);
        }
    }

    const sprite::PropertyType*& Config::operator[](const std::string& key) {
		return map[key];
    }
    
    Config generate_delta_config(AccessLevel access, const pv::File* video, bool include_build_number, std::vector<std::string> additional_exclusions) {
        std::vector<std::string> exclude_fields = {
            "track_pause",
            //"filename",
            "app_name",
            "app_check_for_updates",
            "app_last_update_version",
            "app_last_update_check",
            "video_size",
            "video_info",
            "video_mask",
            "video_length",
            "terminate",
            "cam_limit_exposure",
            "reset_average",
            //"accumulation_sufficient_uniqueness",
            //"output_fields",
            "auto_minmax_size",
            "auto_number_individuals",
            //"output_default_options",
            //"output_annotations",
            "history_matching_log",
            "gui_foi_types",
            "gui_mode",
            "gui_frame",
            "gui_show_infocard",
            "gui_show_timeline",
            "gui_zoom_polygon",
            "gui_displayed_frame",
            "gui_source_video_frame",
            "gui_show_annotation_export_options",
            "gui_show_detect_annotation_import_options",
            "gui_show_export_options",
            "gui_run",
            //"settings_file",
            "nowindow",
            "task",
            "wd",
            "auto_quit",
            "auto_no_outputs",
            "auto_apply", "auto_train",
            "auto_no_results",
            "auto_no_tracking_data",
            "load",
            //"output_dir",
            "auto_categorize",
            "tags_path",
            "analysis_range",
            //"output_prefix",

            /*"detect_model",
            "region_model",
            "detect_format",
            "detect_type",
            "region_resolution",
            "detect_resolution",*/

            "cmd_line",
            "ffmpeg_path",
            "httpd_port",
            "cam_undistort1",
            "cam_undistort2",
            
            // from info utility
            "print_parameters",
            "replace_background",
            "display_average",
            "blob_detail",
            "quiet",
            "write_settings",
            "merge_videos",
            "merge_output_path",
            "merge_background",
            "merge_dir",
            "merge_overlapping_blobs",
            "merge_mode",
            "exec",

            "gpu_torch_no_fixes",

            //"video_conversion_range"
        };
        
        std::set<std::string_view> explicitly_include{
            "meta_source_path",
            "meta_real_width",
            "detect_type",
            "detect_size_filter",
            "meta_encoding",
            "cm_per_pixel",
            "calculate_posture",
            "track_background_subtraction"
        };
        
        if(const auto output_dir = READ_SETTING_WITH_DEFAULT(output_dir, file::Path{});
           not output_dir.empty())
        {
            explicitly_include.insert("output_dir");
        }
        
        if(const auto output_prefix = READ_SETTING_WITH_DEFAULT(output_prefix, file::RelativePath{});
           not output_prefix.empty())
        {
            explicitly_include.insert("output_prefix");
        }
        
        const auto type = READ_SETTING(detect_type, track::detect::ObjectDetectionType_t);
        if(type == track::detect::ObjectDetectionType::yolo)
        {
            explicitly_include.insert({
                "detect_iou_threshold",
                "detect_skeleton",
                "detect_conf_threshold",
                "detect_keypoint_threshold",
                "detect_model",
                "detect_format",
                "detect_classes",
                "detect_keypoint_format",
                "detect_keypoint_names"
            });
        } else {
            explicitly_include.emplace("detect_threshold");
            if(type == track::detect::ObjectDetectionType::sam3
               && not READ_SETTING(detect_sam3_model, std::optional<file::Path>).value_or(file::Path{}).empty())
            {
                explicitly_include.emplace("detect_sam3_model");
            }
        }
        
        /**
         * Exclude some settings based on what would automatically be assigned
         * if they weren't set at all.
         */
        if(READ_SETTING_WITH_DEFAULT(cm_per_pixel, 1_F) == READ_SETTING_WITH_DEFAULT(meta_real_width, 0_F) / READ_SETTING(video_size, Size2).width)
        {
            exclude_fields.push_back("cm_per_pixel");
        }
        
        //if(GUI::instance() && READ_SETTING(frame_rate, int) == GUI::instance()->video_source()->framerate())
        //    exclude_fields.push_back("frame_rate");
        
        /**
         * Write the remaining settings.
         */
        Config result;
        result.excluded += exclude_fields;
        
        if(video) {
            sprite::Map tmp;
            try {
                auto& metadata = video->header().metadata;
                if(metadata.has_value()) {
                    GlobalSettings::write([&](Configuration& config) {
                        sprite::parse_values(sprite::MapSource{ video->filename() }, tmp, metadata.value(), & config.values, {"filename"}, default_config::deprecations());
                    });
                }
                /*if(tmp.has("meta_source_path")
                   //&& tmp.at("meta_source_path").value<file::PathArray>() != READ_SETTING(meta_source_path, file::PathArray)
                   )
                {
                    explicitly_include.insert("meta_source_path");
                }*/
                
            } catch(...) {
                FormatExcept("Error while trying to inspect the metadata of ", video, ".");
            }
        }
        
        auto keys = GlobalSettings::keys();
        //sprite::Map config;
        //docs_map_t docs;
        
        //config = GlobalSettings::get_current_defaults();
        //default_config::get(config, docs, NULL);
        
        for(auto &key : keys) {
            // dont write meta variables. this could be confusing if those
            // are loaded from the video file as well
            if(utils::beginsWith(key, "meta_")
               && not explicitly_include.contains(key))
            {
                result.excluded.emplace_back(key);
                continue;
            }
            
            // UPDATE: write only keys with values that have changed compared
            // to the default options
            
            auto current = GlobalSettings::read_current_default<NoType>(key);
            auto value = GlobalSettings::read_value<NoType>(key);
            
            if(not current.valid()
               || current != value
               || explicitly_include.contains(key))
            {
                if((include_build_number && utils::beginsWith(key, "build"))
                   || explicitly_include.contains(key)
                   || (GlobalSettings::access_level(key) <= access
                       && !contains(exclude_fields, key)
                       && !contains(additional_exclusions, key)))
                {
                    result[(std::string)key] = &value.get();
                    //if(explicitly_include.contains(key))
                        //Print("// saving ", key, " explicitly");
                } else {
                    //Print("// ",key," not part of delta");
                }
            } else {
                //Print("// ", key, " not part of delta (!=)");
            }
        }
        
        return result;
    }

#if defined(__APPLE__)
inline bool isRunningInAppBundle() {
    char path[PATH_MAX];
    uint32_t size = sizeof(path);
    if (_NSGetExecutablePath(path, &size) == 0) {
        std::string execPath(path);
        // Find the .app bundle marker
        auto pos = execPath.find(".app/Contents/MacOS/");
        return pos != std::string::npos;
    }
    return false;
}
#endif
    
    /// Resolve whole dot components without following directory or filename symlinks.
    file::Path resolve_relative_path(const file::Path& path) {
        if(path.str().find('.') == std::string::npos)
            return path;
        const auto components = path.split();
        if(not contains(components, ".") && not contains(components, ".."))
            return path;
        if(not path.is_absolute()) {
            const auto absolute = path.absolute();
            return absolute.lexically_normal().value_or(absolute);
        }
        if(auto normalized = path.lexically_normal())
            return *normalized;
        return path.absolute();
    }

    void register_default_locations() {
        file::DataLocation::register_path("app", [](const Configuration& map, file::Path path) -> file::Path {
            if(path.is_absolute())
                return resolve_relative_path(path);

            auto wd = map.at("wd").value<file::Path>();
#if defined(TREX_CONDA_PACKAGE_INSTALL)
            auto conda_prefix = ::default_config::conda_environment_path();
            if(!conda_prefix.empty()) {
                wd = conda_prefix / "usr" / "share" / "trex";
            }
#elif __APPLE__
            if(isRunningInAppBundle()) {
                wd = wd / ".." / "Resources";
            }
#endif
            return resolve_relative_path(path.empty() ? wd : wd / path);
        });
        
        file::DataLocation::register_path("default.settings", [](const Configuration& map, file::Path) -> file::Path {
            auto settings_file = file::DataLocation::parse("app", "default.settings", &map);
            if(settings_file.empty())
                throw U_EXCEPTION("settings_file is an empty string.");
            
            return settings_file;
        });
        
        file::DataLocation::register_path("settings", [](const Configuration& map, file::Path path) -> file::Path {
            if(path.empty())
                path = map.at("settings_file").value<Path>();
            if(path.empty()) {
                path = map.at("filename").value<file::Filename>().path();
                if(path.has_extension("pv"))
                    path = path.remove_extension();
            }
            if(path.empty()) {
                const auto source = map.at("source").value<file::PathArray>();
                if(settings::is_camera_source(source))
                    path = *source.expression();
                else
                    path = file::find_basename(file::DataLocation::parse("input", source, &map));
            }
            
            if(path.empty())
                return "";
            
            if(not path.has_extension("settings"))
                path = path.add_extension("settings");
            
            if(not path.is_absolute()) {
                auto settings_file = file::DataLocation::parse("output", path, &map);
                if(settings_file.empty())
                    throw U_EXCEPTION("settings_file is an empty string.");
                
                return settings_file;
            } else {
                return resolve_relative_path(path);
            }
        });
        
        file::DataLocation::register_path("output_settings", [](const Configuration& map, file::Path) -> file::Path {
            file::Path settings_file = map.at("filename").value<file::Filename>().path();
            if(settings_file.empty())
                throw U_EXCEPTION("settings_file is an empty string.");
            
            if(!settings_file.has_extension() || settings_file.extension() != "settings")
                settings_file = settings_file.add_extension("settings");
            
            return file::DataLocation::parse("output", settings_file, &map);
        });
        
        file::DataLocation::register_path("backup_settings", [](const Configuration& map, file::Path) -> file::Path {
            file::Path settings_file(map.at("filename").value<file::Filename>().path());
            if(settings_file.empty())
                throw U_EXCEPTION("settings_file (and like filename) is an empty string.");
            
            if(!settings_file.has_extension() || settings_file.extension() != "settings")
                settings_file = settings_file.add_extension("settings");
            
            return file::DataLocation::parse("output", "backup", &map) / settings_file;
        });
        
        file::DataLocation::register_path("screen_recordings", [](const Configuration& map, file::Path) -> file::Path {
            auto filename = READ_SETTING(filename, file::Filename).path();
            if(filename.has_extension("pv"))
                filename = filename.remove_extension();
            return file::DataLocation::parse("output", file::Path("clips") / filename, &map);
        });
        
        file::DataLocation::register_path("input", [](const Configuration&, file::Path filename) -> file::Path {
            if(filename.empty())
                return {};
            return resolve_relative_path(file::from_launch_dir(filename));
        });
        
        file::DataLocation::register_path("project", [](const Configuration&map, file::Path filename) -> file::Path {
            if(filename.empty())
                return {};
            const auto abs = resolve_relative_path(file::from_launch_dir(filename));
            const auto stored = file::DataLocation::parse("project", file::PathArray::from_file(abs), &map);
            return stored[0];
        });

        file::DataLocation::register_paths("project", [](const Configuration&map, const file::PathArray& source) -> file::PathArray {
            if(source.empty_or_invalid() || settings::is_camera_source(source))
                return source;
            
            /// the pv file will be in the output folder unless its directly selected by source.
            /// so any related files will need to be resolved there as the "old" project folder.
            file::Path base;
            if(map.opened_pv.has_value()
               && not map.opened_pv->remove_filename().empty())
            {
                base = map.opened_pv->remove_filename();
                
            } else {
                /// for some reason we do not have the `opened_pv` set. slightly weird, but try to recover.
                auto original_source = map.value_with_default("source", file::PathArray{}).resolve_if();
                Print("* original source = ", original_source);
                
                if(original_source.has_single_match("pv")) {
                    auto p = original_source[0].remove_filename();
                    base = p;
                } else {
                    base = file::DataLocation::parse("output", "data", &map).remove_filename();
                }
            }
            
            // Looking up a child preserves the project's spelling even when its directory is a symlink.
            //const auto base = file::DataLocation::parse("output", "data", &map).remove_filename();
            if(base.is_absolute()) {
                if(auto relative = file::lexically_relative(source, base, max_relative_levels)) {
                    if(settings::is_camera_source(*relative))
                        return file::PathArray::from_file(file::Path(*relative->expression()));
                    return *relative;
                }
            }

            return source;
        });

        file::DataLocation::register_path("output", [](const Configuration& map, file::Path filename) -> file::Path {
            if(filename.empty())
                return {};
            
            auto output_prefix = map.value_with_default("output_prefix", file::RelativePath{});
            auto output_dir = map.value_with_default("output_dir", file::Path{});
            
            const auto launch = file::from_launch_dir();
            
            auto absolute = filename.is_absolute();
            if(absolute) {
                /// we have an absolute input file, so we only have to check output directory / prefix
                return resolve_relative_path(filename);
            }
            
            std::optional<std::vector<file::Path>> components;
            auto fallback_directory = launch;
            
            /// a defined `output_dir` takes prescedence over source location
            /// when it comes to outputs. otherwise we'll use the `launch` as
            /// fallback if necessary.
            if(output_dir.empty()) {
                /// but if none is set, replace fallback directory with the source directory
                /// (i.e. the folder where the video source is located)
                const auto requested = map.value_with_default("source", file::PathArray{});
                const auto source = settings::is_camera_source(requested)
                    ? file::PathArray::from_files({}) 
                    : requested.resolve_if();
                if(source.has_single_match()) //! TODO: or if we have a combined parent?
                {
                    auto p = file::DataLocation::parse("input", source.get_paths().front(), &map);
                    if(p.is_absolute()) {
                        /// if its a relative path, apply it:
                        p = p.remove_filename();
                        if(not p.empty()) {
                            fallback_directory = p;
                        }
                    } else {
                        p = p.remove_filename();
                        if(not p.empty()) {
                            fallback_directory = fallback_directory / p;
                        }
                    }
                }
            }
            
            std::vector<file::Path> c;
            
            /// by default, an empty / unset `output_path` implicitly references the
            /// launch directory. if an input `source` is set with an absolute path,
            /// that overrides the launch directory:
            if(output_dir.empty()) {
                /// we did not set `output_dir` so we will set it to launch directory
                c.push_back(fallback_directory);
                
            } else {
                if(not output_dir.is_absolute()) {
                    c.push_back(fallback_directory);
                }
                c.push_back(output_dir);
            }
            
            if(not output_prefix.empty()) {
                c.push_back(output_prefix.path());
            }
            
            c.push_back(filename);
            
            components = std::move(c);
            
            filename = {};
            for(auto &element : *components) {
                if(element.empty())
                    continue;
                
                if(filename.empty())
                    filename = element;
                else
                    filename = filename / element;
            }
            
            return resolve_relative_path(filename);
        });

        file::DataLocation::register_paths("output", [](const Configuration& map, const file::PathArray& source) {
            std::optional<file::PathArray> matches;
            const auto& files = source.needs_resolving()
                ? matches.emplace(source.resolved_at(file::DataLocation::parse("output", ".", &map)))
                : source;
            std::vector<file::Path> paths;
            paths.reserve(files.size());
            for(const auto& path : files)
                paths.push_back(file::DataLocation::parse("output", path, &map));
            return file::PathArray::from_files(std::move(paths));
        });
    }

}
