#pragma once

#include <commons.pc.h>
#include <misc/Image.h>
#include <misc/bid.h>
#include <processing/BlobWeakPtr.h>
#include <core/default_config.h>
#include <misc/frame_t.h>
#include <misc/ranges.h>
#include <core/Border.h>

namespace cmn {
class Background;
}

namespace cmn::gui {
class Transform;
}

namespace track {
class Individual;
struct PostureStuff;

namespace image {

std::tuple<cmn::Image::Ptr, cmn::Vec2>
calculate_normalized_image(const cmn::gui::Transform &midline_transform,
                           const pv::BlobWeakPtr& blob,
                           float midline_length,
                           const cmn::Size2 &output_size,
                           bool use_legacy,
                           const cmn::Background* background);

std::optional<cmn::Vec2>
calculate_normalized_image_cached(cv::Mat& mask,
                                  cv::Mat& image,
                                  Image& output,
                                  const cmn::gui::Transform &midline_transform,
                                  const pv::BlobWeakPtr& blob,
                                  float midline_length,
                                  const cmn::Size2 &output_size,
                                  bool use_legacy,
                                  const cmn::Background* background,
                                  std::optional<double> scale_override = std::nullopt);

std::tuple<cmn::Image::Ptr, cmn::Vec2>
calculate_normalized_diff_image(const cmn::gui::Transform &midline_transform,
                                const pv::BlobWeakPtr& blob,
                                float midline_length,
                                const cmn::Size2 &output_size,
                                bool use_legacy,
                                const cmn::Background* background);

std::optional<cmn::Vec2>
calculate_normalized_diff_image_cached(cv::Mat& mask,
                                       cv::Mat& image,
                                       Image& output,
                                       const cmn::gui::Transform &midline_transform,
                                       const pv::BlobWeakPtr& blob,
                                       float midline_length,
                                       const cmn::Size2 &output_size,
                                       bool use_legacy,
                                       const cmn::Background* background,
                                       std::optional<double> scale_override = std::nullopt);

std::optional<cmn::Vec2>
calculate_diff_image_cached(cv::Mat& mask,
                            cv::Mat& image,
                            Image& output,
                            pv::BlobWeakPtr blob,
                            const cmn::Size2& output_size,
                            const cmn::Background* background);

std::tuple<cmn::Image::Ptr, cmn::Vec2>
calculate_diff_image(pv::BlobWeakPtr blob,
                     const cmn::Size2& output_size,
                     const cmn::Background* background);

}

namespace constraints {

struct FilterCache {
    cmn::Float2_t median_midline_length_px{-1};
    cmn::Float2_t median_number_outline_pts{-1};
    cmn::Float2_t midline_length_px_std{-1}, outline_pts_std{-1};
    cmn::Float2_t median_angle_diff{-1};
    
    bool empty() const { return median_midline_length_px == -1; }
    bool has_std() const { return midline_length_px_std != -1; }
    
    std::string toStr() const;
    static consteval std::string_view class_name() {
        return "FilterCache";
    }
    
    static void clear();
};

std::tuple<cmn::Image::Ptr, cmn::Vec2> diff_image(
    const default_config::individual_image_normalization_t::Class &normalize,
    pv::BlobWeakPtr blob,
    const cmn::gui::Transform& midline_transform,
    float median_midline_length_px,
    const cmn::Size2& output_shape,
    const cmn::Background* background);

std::optional<cmn::Vec2> diff_image_cached(
    cv::Mat& mask,
    cv::Mat& image,
    Image& output,
    const default_config::individual_image_normalization_t::Class &normalize,
    pv::BlobWeakPtr blob,
    const cmn::gui::Transform& midline_transform,
    float median_midline_length_px,
    const cmn::Size2& output_shape,
    const cmn::Background* background,
    double* used_scale = nullptr);

std::shared_ptr<FilterCache> local_midline_length(const Individual *fish,
                                                  const cmn::Range<cmn::Frame_t>& segment,
                                                  const track::Border* border,
                                                  const bool calculate_std = false);

std::shared_ptr<FilterCache>
local_midline_length(const Individual *fish,
                     cmn::Frame_t frame,
                     const track::Border* border,
                     const bool calculate_std = false);

}


}
