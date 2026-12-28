#pragma once

#include <commons.pc.h>
#include <misc/GlobalSettings.h>
#include <misc/Path.h>
#include <processing/encoding.h>

namespace pv {
class File;
}

ENUM_CLASS(track::detect::, ObjectDetectionType, none, yolo, sam3, background_subtraction, precomputed);
ENUM_CLASS(track::detect::, ObjectDetectionFormat, none, boxes, masks, poses, obb, points);

ENUM_CLASS_HAS_DOCS_NAMESPACE(track::detect::, ObjectDetectionType)
ENUM_CLASS_HAS_DOCS_NAMESPACE(track::detect::, ObjectDetectionFormat)

namespace track::detect {
using ObjectDetectionType_t = std::optional<ObjectDetectionType::Class>;
using ObjectDetectionFormat_t = ObjectDetectionFormat::Class;
}

namespace default_config {
    using namespace cmn;

/// the maximum number of relative path ../ levels inside
/// e.g. `meta_source_path`.
constexpr static uint8_t max_relative_levels = 3;

/// @brief  patharray typed keys that must be saved relative to the project directory
/// @note   Currently only "meta_source_path" is considered project-relative.
static constexpr auto project_relative_keys = std::array{
    "meta_source_path",
    "detect_precomputed_file"
};

void make_ready_for_export(sprite::Map& values, const ExtendableVector& exclude = {});

    using graphs_type = std::vector<std::pair<std::string, std::vector<std::string>>>;
    using default_options_type = std::unordered_map<std::string, std::vector<std::string>>;
    
    const std::string& homedir();
    void get(Configuration& config);

    void execute_settings_string(const std::string& content, const file::Path& source, AccessLevelType::Class level, const std::vector<std::string>& exclude = {});
    bool execute_settings_file(const file::Path& source, AccessLevelType::Class level, const std::vector<std::string>& exclude = {});

    const Deprecations& deprecations();

    struct Config {
        std::map<std::string, const sprite::PropertyType*> map;
        ExtendableVector excluded;
        void write_to(sprite::Map& other) const;
        const sprite::PropertyType*& operator[](const std::string& key);
    };

    std::string to_settings(const Config&);
    Config generate_delta_config(AccessLevel level, const pv::File* = nullptr, bool include_build_number = false, std::vector<std::string> additional_exclusions = {});
    void register_default_locations();

    file::Path conda_environment_path();

    /*template<typename T>
    struct HasDocsMethod
    {
        template<typename U, size_t (U::*)() const> struct SFINAE {};
        template<typename U> static char Test(SFINAE<U, &U::used_memory>*);
        template<typename U> static int Test(...);
        static const bool Has = sizeof(Test<T>(0)) == sizeof(char);
    };*/
}

ENUM_CLASS(default_config::, heatmap_normalization_t, none, value, cell, variance)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, heatmap_normalization_t)

ENUM_CLASS(default_config::, individual_image_normalization_t, none, moments, posture, legacy)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, individual_image_normalization_t)


ENUM_CLASS(default_config::, gpu_verbosity_t, silent, full, oneline)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, gpu_verbosity_t)

ENUM_CLASS(default_config::, gui_recording_format_t, avi, mp4, jpg, png)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, gui_recording_format_t)

ENUM_CLASS(default_config::, peak_mode_t, pointy, broad)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, peak_mode_t)

ENUM_CLASS(default_config::, matching_mode_t, tree, approximate, hungarian, benchmark, automatic, none)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, matching_mode_t)

ENUM_CLASS(default_config::, output_format_t, csv, npz)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, output_format_t)

ENUM_CLASS(default_config::, output_invalid_t, inf, nan)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, output_invalid_t)

ENUM_CLASS(default_config::, app_update_check_t, none, manually, automatically)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, app_update_check_t)

ENUM_CLASS(default_config::, blob_split_algorithm_t, threshold, threshold_approximate, fill, none)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, blob_split_algorithm_t)

ENUM_CLASS(default_config::, visual_identification_version_t, current, v200, v119, v118_3, v110, v100, convnext_base, vgg_16, vgg_19, mobilenet_v3_small, mobilenet_v3_large, inception_v3, resnet_50_v2, efficientnet_b0, resnet_18, vit_s8_dino)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, visual_identification_version_t)

ENUM_CLASS(default_config::, TRexTask_t, none, track, convert, annotate, rst)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, TRexTask_t)

ENUM_CLASS(default_config::, gpu_torch_device_t, automatic, cuda, mps, cpu, webgpu)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, gpu_torch_device_t)

ENUM_CLASS(default_config::, detect_pose_bbx_t, yolo, keypoints)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, detect_pose_bbx_t)

ENUM_CLASS(default_config::, detect_rfdetr_resize_mode_t, automatic, native, letterbox, rectangular)
ENUM_CLASS_HAS_DOCS_NAMESPACE(default_config::, detect_rfdetr_resize_mode_t)

namespace default_config {
    individual_image_normalization_t::Class valid_individual_image_normalization(individual_image_normalization_t::Class = individual_image_normalization_t::none);

    using TRexTask = TRexTask_t::Class;

/**
 * Finds keypoint indexes from user-defined X/Y/V pose fields, using numeric names
 * ("poseX0", "poseY0", "poseV0") or configured names ("poseX_head", "poseY_head", "poseV_head").
 *
 * @param output_fields The list of existing fields, e.g. from SETTING(output_fields).
 * @return A set of numeric indexes that the user has added.
 */
std::set<uint8_t> find_user_defined_pose_fields(const std::vector<std::pair<std::string, std::vector<std::string>>>& output_fields);

/**
 * Generates X/Y/V pose fields using "poseX_<name>", "poseY_<name>", "poseV_<name>"
 * for named keypoints, and "poseX<index>", "poseY<index>", "poseV<index>" for unnamed keypoints.
 *
 * @return A vector of all possible pose fields.
 */
std::tuple<std::vector<size_t>, std::vector<std::pair<std::string, std::vector<std::string>>>> list_auto_pose_fields();

/**
 * Returns auto-generated pose fields for keypoint indexes that have no manually
 * defined pose component in the current output_fields setting.
 *
 * @return A vector of newly needed X/Y/V pose fields.
 */
std::vector<std::pair<std::string, std::vector<std::string>>> add_missing_pose_fields();


file::Path resolve_relative_path(const file::Path& path);
}

ENUM_CLASS(cmn::gui::, mode_t, raw, tracking, annotate)

namespace cmn {
ENUM_CLASS_HAS_DOCS(meta_encoding_t)
}
