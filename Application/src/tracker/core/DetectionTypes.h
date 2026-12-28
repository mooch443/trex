#pragma once
#include <commons.pc.h>
#include <misc/Path.h>
#include <core/default_config.h>

namespace track::detect::yolo::names {

using owner_map_t = cmn::blob::ObjectClass_t;
using map_t = std::map<uint16_t, std::string_view>;
using vec_t = std::vector<std::string_view>;

vec_t get_vector();
map_t get_map();

std::optional<cmn::blob::Pose::Skeleton> get_skeleton(uint8_t clid, const std::optional<cmn::blob::Pose::Skeletons>&);

}

namespace track::detect {

// Registers a fallback on this thread until scope exit; an empty lookup suppresses it.
class TREX_EXPORT TemporaryClassNames {
    std::function<yolo::names::owner_map_t()> _lookup;
    TemporaryClassNames* _previous;

    static yolo::names::owner_map_t current();
    friend struct PredictionFilter;

public:
    explicit TemporaryClassNames(std::function<yolo::names::owner_map_t()> lookup = {});
    ~TemporaryClassNames();
    TemporaryClassNames(const TemporaryClassNames&) = delete;
    TemporaryClassNames& operator=(const TemporaryClassNames&) = delete;
};

struct PredictionFilter {
    std::vector<uint16_t> detect_only;
    std::optional<std::vector<uint16_t>> _inverted_from;
    
    std::string toStr() const;
    glz::generic to_json() const;
    static consteval std::string_view class_name() { return "PredictionFilter"; }
    
    static std::vector<uint16_t> invert(const std::vector<uint16_t>& ids, const yolo::names::map_t& detect_classes);
    static std::optional<uint16_t> class_id_for(std::string_view search, const yolo::names::map_t& detect_classes);
    static PredictionFilter fromStr(std::string_view sv);
    
    auto operator<=>(const PredictionFilter& other) const = default;
    bool operator==(const PredictionFilter& other) const noexcept = default;
    
    auto begin() const { return detect_only.begin(); }
    auto end() const { return detect_only.end(); }
    bool empty() const noexcept { return detect_only.empty(); }
    bool contains(uint16_t obj) const noexcept {
        return cmn::contains(detect_only, obj);
    }
    bool allowed(uint16_t) const;
};

}

namespace EnumMeta {
/// add a tag checker for whether a customparser is available for a given enum class
template<> struct HasCustomParser<track::detect::ObjectDetectionType::Class> : std::true_type {
    static const track::detect::ObjectDetectionType::Class& fromStr(cmn::StringLike auto&& str);
};

}

namespace EnumMeta {

const track::detect::ObjectDetectionType::Class&
HasCustomParser<track::detect::ObjectDetectionType::Class>::fromStr(cmn::StringLike auto&& str) {
    using namespace track::detect;
    if(str == "yolo" || str == "yolo8") {
        return ObjectDetectionType::yolo;
    } else if(str == "sam3") {
        return ObjectDetectionType::sam3;
    } else if(str == "background_subtraction") {
        return ObjectDetectionType::background_subtraction;
    } else if(str == "precomputed") {
        return ObjectDetectionType::precomputed;
    }
    return ObjectDetectionType::none;
}

}

namespace track::detect {

ObjectDetectionType_t detection_type();
ObjectDetectionFormat_t detection_format();

struct TREX_EXPORT ModelConfig;
cmn::Size2 get_model_image_size(const ModelConfig* model = nullptr, cmn::Size2 source_size = {});

struct KeypointFormat {
    uint8_t n_points{0};
    uint8_t n_dims{0};
    
    constexpr bool operator==(const KeypointFormat&) const = default;
    glz::generic to_json() const;
    std::string toStr() const;
    static KeypointFormat fromStr(cmn::StringLike auto&& str) {
        if(str == "null") {
            return KeypointFormat{};
        }
        auto pair = cmn::Meta::fromStr<std::pair<uint8_t, uint8_t>>(str);
        return KeypointFormat{
            .n_points = pair.first,
            .n_dims = pair.second
        };
    }
    constexpr bool valid() const {
        return n_points != 0 && n_dims != 0;
    }
    static consteval std::string_view class_name() { return "KeypointFormat"; }
};

struct KeypointNames {
    std::optional<std::map<size_t, std::string>> names;
    
    std::optional<std::string> name(size_t index) const;
    
    constexpr bool operator==(const KeypointNames&) const = default;
    glz::generic to_json() const;
    std::string toStr() const;
    static KeypointNames fromStr(cmn::StringLike auto&& str) {
        auto sv = cmn::utils::string_like_view(std::forward<decltype(str)>(str));
        if(sv == "null" || sv.empty()) {
            return KeypointNames{};
        }
        
        if(sv.front() == '['
           || sv.back() == ']')
        {
            auto array = cmn::Meta::fromStr<std::vector<std::string>>(sv);
            KeypointNames names{.names = std::map<size_t, std::string>{}};
            for(size_t i = 0; i < array.size(); ++i) {
                (*names.names)[i] = std::move(array[i]);
            }
            return names;
        }
        
        return KeypointNames{
            .names = cmn::Meta::fromStr<std::map<size_t, std::string>>(sv)
        };
    }
    bool valid() const {
        return names.has_value();
    }
    static consteval std::string_view class_name() { return "KeypointNames"; }
};

class Bone {
public:
    static constexpr size_t dimensions = 3u;
    float x;
    float y;
    float conf;

    /// Checks pose coordinate bounds. The origin is reserved for missing joints.
    bool valid() const {
        // Pose coordinates reserve the high bit of X for visibility.
        return x >= 0.f && x < 0x8000 && y >= 0.f && y < 0x10000
            && (x != 0.f || y != 0.f);
    }

    /// Requires valid coordinates and finite, positive confidence at or above the threshold.
    bool is_visible(float threshold) const {
        return conf > 0.f && conf >= threshold && std::isfinite(conf) && valid();
    }

    std::string toStr() const {
        return "Bone<" + cmn::Meta::toStr(x) + "," + cmn::Meta::toStr(y) + ">";
    }
};

static_assert(sizeof(float) == 4u
              && std::is_standard_layout_v<Bone> && std::is_trivially_copyable_v<Bone>
              && sizeof(Bone) == Bone::dimensions * sizeof(float));

class Keypoint {
public:
    std::vector<Bone> bones;
    std::string toStr() const;
    const Bone& bone(size_t index) const;
    cmn::blob::Pose toPose(float threshold) const;
};

struct DetectResolution {
    uint16_t width{640}, height{640};

    cmn::Size2 padded_size(cmn::Size2 source, uint16_t step) const;
    static cv::Scalar padding_color(uint16_t step) {
        // RF-DETR uses dataset-fixer's RGB fill for letterbox and rectangular inputs.
        return step ? cv::Scalar(124, 116, 104, 255) : cv::Scalar::all(114);
    }
    
    bool operator==(const DetectResolution&) const = default;
    bool operator!=(const DetectResolution&) const = default;
    auto operator<=>(const DetectResolution& other) const = default;
    
    explicit operator cmn::Vec2() const {
        return cmn::Vec2(width, height);
    }
    
    static DetectResolution fromStr(cmn::StringLike auto&& str) {
        if(cmn::utils::beginsWith(str, '[')) {
            auto pair = cmn::Meta::fromStr<std::vector<uint16_t>>(str);
            if(pair.empty())
                return {};
            
            uint16_t height = pair.front();
            uint16_t width = height;
            if(pair.size() > 1)
                width = pair.back();
            return {height, width};
            
        } else {
            auto width = cmn::Meta::fromStr<uint16_t>(str);
            return {width, width};
        }
    }
    
    glz::generic to_json() const;
    std::string toStr() const;
    static consteval std::string_view class_name() { return "DetectResolution"; }
};

namespace yolo {
/// returns true if the given filename is a valid model name
/// that can be automatically retrieved from the ultralytics repo
bool is_valid_default_model(const std::string&);

/// Resolves the detection model from the supplied snapshot or within a global settings read.
cmn::file::Path current_detect_model_path(const cmn::Configuration* source = nullptr);
cmn::file::Path current_region_model_path(const cmn::Configuration* = nullptr);
std::vector<cmn::file::Path> detect_model_candidates(cmn::file::Path detect_model);
bool valid_model(const cmn::file::Path&, const cmn::file::FilesystemInterface& = cmn::file::RealFilesystem{});
bool is_default_model(const cmn::file::Path&);
std::string default_model();
}

}

namespace track::vi {

struct VIWeights {
    enum Status {
        NONE,
        PROGRESS,
        FINISHED
    };
    
    cmn::file::Path _path;
    std::optional<double> _uniqueness{};
    bool _loaded{false};
    Status _status{NONE};
    std::optional<uint64_t> _modified{};
    std::optional<detect::DetectResolution> _resolution{};
    std::optional<uint8_t> _num_classes{};
    std::string _model_type;
    std::map<std::string, std::string> _training_settings;
    
    auto operator<=>(const VIWeights& other) const = default;
    constexpr bool valid() const { return loaded() && status() != NONE; }
    constexpr bool finished() const { return loaded() && status() == FINISHED; }
    constexpr bool loaded() const { return _loaded; }
    const auto& path() const { return _path; }
    auto uniqueness() const { return _uniqueness; }
    Status status() const { return _status; }
    auto modified() const { return _modified; }
    auto resolution() const { return _resolution; }
    auto classes() const { return _num_classes; }
    
    std::string toStr() const;
    static VIWeights fromStr(const std::string&);
    static consteval std::string_view class_name() { return "VIWeights"; }
    glz::generic to_json() const;
};

}

namespace glz {
   template <>
   struct meta<track::vi::VIWeights> {
      using T = track::vi::VIWeights;
      static constexpr auto value = object(
         "path",       &T::_path,
         "uniqueness", &T::_uniqueness,
         "loaded",     &T::_loaded,
         "status",     &T::_status,
         "modified",   &T::_modified,
         "resolution", &T::_resolution,
         "num_classes", &T::_num_classes,
         "model_type", &T::_model_type,
         "training_settings", &T::_training_settings
      );
   };

    template <>
    struct from<JSON, track::detect::DetectResolution>
    {
        template <auto Opts>
        static void op(track::detect::DetectResolution& value, auto&&... args)
        {
            std::array<int,2> arr;
            parse<JSON>::op<Opts>(arr, args...);
            value.width = arr[0];
            value.height = arr[1];
        }
    };

    template <>
    struct to<JSON, track::detect::DetectResolution>
    {
        template <auto Opts>
        static void op(const track::detect::DetectResolution& value, auto&&... args) noexcept
        {
            std::array<int,2> arr{value.width, value.height};
            serialize<JSON>::op<Opts>(arr, args...);
        }
    };
}
