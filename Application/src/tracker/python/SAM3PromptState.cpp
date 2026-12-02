#include <python/SAM3PromptState.h>

namespace track {

namespace {

double clamp_unit(double value)
{
    return std::clamp(value, 0.0, 1.0);
}

bool is_normalized_point(const Vec2& point)
{
    return point.x >= 0.f && point.x <= 1.f
        && point.y >= 0.f && point.y <= 1.f;
}

bool is_normalized_box(const Bounds& box)
{
    return box.x >= 0.f && box.y >= 0.f
        && box.width >= 0.f && box.height >= 0.f
        && box.x + box.width <= 1.f
        && box.y + box.height <= 1.f;
}

detect::Sam3PromptPayload normalize_prompt_payload(const detect::Sam3PromptPayload& src,
                                                   double full_width,
                                                   double full_height,
                                                   double model_width,
                                                   double model_height,
                                                   const TileGeometry& geometry)
{
    if(full_width <= 0.0 || full_height <= 0.0
       || model_width <= 0.0 || model_height <= 0.0)
    {
        return src;
    }

    const auto map_point = [&](double source_x, double source_y) {
        const auto tile = geometry.to_tile(SourceCoord(
            static_cast<float>(source_x),
            static_cast<float>(source_y)));
        return Vec2(
            clamp_unit(double(tile.x) / model_width),
            clamp_unit(double(tile.y) / model_height));
    };

    detect::Sam3PromptPayload normalized = src;
    if(std::holds_alternative<std::vector<Vec2>>(src.value)) {
        normalized.value = std::vector<Vec2>{};
        auto& dst_points = normalized.points();
        dst_points.reserve(src.points().size());
        for(const auto& point : src.points()) {
            const double source_x = is_normalized_point(point) ? double(point.x) * full_width : double(point.x);
            const double source_y = is_normalized_point(point) ? double(point.y) * full_height : double(point.y);
            dst_points.emplace_back(map_point(source_x, source_y));
        }
    } else if(std::holds_alternative<std::vector<Bounds>>(src.value)) {
        normalized.value = std::vector<Bounds>{};
        auto& dst_boxes = normalized.boxes();
        dst_boxes.reserve(src.boxes().size());
        for(const auto& box : src.boxes()) {
            const double source_x = is_normalized_box(box) ? double(box.x) * full_width : double(box.x);
            const double source_y = is_normalized_box(box) ? double(box.y) * full_height : double(box.y);
            const double source_w = is_normalized_box(box) ? double(box.width) * full_width : double(box.width);
            const double source_h = is_normalized_box(box) ? double(box.height) * full_height : double(box.height);
            const auto p0 = map_point(source_x, source_y);
            const auto p1 = map_point(source_x + source_w, source_y + source_h);
            dst_boxes.emplace_back(
                p0.x,
                p0.y,
                std::max(0.f, p1.x - p0.x),
                std::max(0.f, p1.y - p0.y)
            );
        }
    }

    return normalized;
}

void append_normalized_prompt_list(detect::Sam3PromptList& dst,
                                   const detect::Sam3PromptList& src,
                                   double full_width,
                                   double full_height,
                                   double model_width,
                                   double model_height,
                                   const TileGeometry& geometry)
{
    dst.reserve(dst.size() + src.size());
    for(const auto& prompt : src) {
        dst.push_back(normalize_prompt_payload(prompt, full_width, full_height, model_width, model_height, geometry));
    }
}

std::pair<double, double> source_extent_for(const std::vector<detect::YoloImage>& images,
                                            uint32_t frame_id)
{
    double width = 1.0;
    double height = 1.0;
    for(const auto& image : images) {
        if(image.orig_id != frame_id)
            continue;
        const auto& region = image.geometry.source_region;
        width = std::max(width, double(region.x + region.width));
        height = std::max(height, double(region.y + region.height));
    }
    return {width, height};
}

uint64_t make_prompt_object_id(Frame_t frame, size_t prompt_index, size_t box_index)
{
    const auto frame_bits = uint64_t(frame.valid() ? frame.get() + 1u : 0u);
    return (frame_bits << 32u)
         | ((uint64_t(prompt_index & 0xFFFFu) << 16u) | uint64_t(box_index & 0xFFFFu));
}

detect::Sam3PromptPayload make_single_box_prompt(const Bounds& box)
{
    detect::Sam3PromptPayload prompt;
    prompt.value = std::vector<Bounds>{box};
    return prompt;
}

void absorb_frame_prompts(
  detect::Sam3MaterializedPromptState& state,
  Frame_t prompt_frame,
  const detect::Sam3PromptList& prompt_list,
  bool replace_shared_prompts,
  bool include_points)
{
    detect::Sam3PromptList frame_shared_prompts;
    detect::Sam3PromptList frame_points;

    for(size_t prompt_index = 0; prompt_index < prompt_list.size(); ++prompt_index) {
        const auto& prompt = prompt_list[prompt_index];
        switch(prompt.type()) {
            case detect::Sam3PromptType::none:
                break;
            case detect::Sam3PromptType::text:
                frame_shared_prompts.push_back(prompt);
                break;
            case detect::Sam3PromptType::points:
                frame_points.push_back(prompt);
                break;
            case detect::Sam3PromptType::boxes:
                for(size_t box_index = 0; box_index < prompt.boxes().size(); ++box_index) {
                    detect::Sam3PromptObjectRef object;
                    object.id = make_prompt_object_id(prompt_frame, prompt_index, box_index);
                    object.seed_frame = prompt_frame;
                    object.prompt_index = prompt_index;
                    object.box_index = box_index;
                    object.seed_box = prompt.boxes()[box_index];
                    object.positive_prompts.push_back(make_single_box_prompt(object.seed_box));
                    state.objects.push_back(std::move(object));
                }
                break;
        }
    }

    if(not frame_shared_prompts.empty()) {
        if(replace_shared_prompts) {
            state.shared_prompts = std::move(frame_shared_prompts);
        } else {
            state.shared_prompts.insert(
                state.shared_prompts.end(),
                frame_shared_prompts.begin(),
                frame_shared_prompts.end());
        }
    }

    if(include_points && not frame_points.empty()) {
        state.legacy_points = std::move(frame_points);
    }
}

} // namespace

detect::Sam3MaterializedPromptState materialize_sam3_prompt_state(
  Frame_t frame_index,
  const std::optional<detect::Sam3Prompts>& prompts_by_frame)
{
    detect::Sam3MaterializedPromptState state;
    if(not prompts_by_frame) {
        return state;
    }

    if(auto it = prompts_by_frame->find(Frame_t{}); it != prompts_by_frame->end()) {
        absorb_frame_prompts(
            state,
            Frame_t{},
            it->second,
            true,
            true);
    }

    if(auto it = prompts_by_frame->find(frame_index); it != prompts_by_frame->end()) {
        absorb_frame_prompts(
            state,
            frame_index,
            it->second,
            true,
            true);
    }

    return state;
}

detect::Sam3MaterializedPromptState materialize_sam3_prompt_snapshot_state(
  Frame_t frame_index,
  const std::optional<detect::Sam3Prompts>& prompts_by_frame)
{
    detect::Sam3MaterializedPromptState state;
    if(not prompts_by_frame) {
        return state;
    }

    if(auto it = prompts_by_frame->find(Frame_t{}); it != prompts_by_frame->end()) {
        absorb_frame_prompts(
            state,
            Frame_t{},
            it->second,
            true,
            true);
    }

    for(const auto& [prompt_frame, prompt_list] : *prompts_by_frame) {
        if(not prompt_frame.valid()) {
            continue;
        }
        if(prompt_frame > frame_index) {
            break;
        }

        absorb_frame_prompts(
            state,
            prompt_frame,
            prompt_list,
            true,
            prompt_frame == frame_index);
    }

    return state;
}

detect::Sam3PromptList flatten_sam3_prompt_state(
  const detect::Sam3MaterializedPromptState& state)
{
    detect::Sam3PromptList flattened;
    flattened.reserve(
        state.shared_prompts.size()
        + state.legacy_points.size()
        + std::accumulate(
            state.objects.begin(),
            state.objects.end(),
            size_t(0),
            [](size_t total, const detect::Sam3PromptObjectRef& object) {
                return total + object.positive_prompts.size();
            }));

    flattened.insert(flattened.end(), state.shared_prompts.begin(), state.shared_prompts.end());
    for(const auto& object : state.objects) {
        flattened.insert(flattened.end(), object.positive_prompts.begin(), object.positive_prompts.end());
    }
    flattened.insert(flattened.end(), state.legacy_points.begin(), state.legacy_points.end());
    return flattened;
}

bool erase_sam3_prompt_object(
  detect::Sam3Prompts& prompts_by_frame,
  uint64_t object_id)
{
    for(auto frame_it = prompts_by_frame.begin(); frame_it != prompts_by_frame.end(); ++frame_it) {
        auto& prompt_list = frame_it->second;
        for(size_t prompt_index = 0; prompt_index < prompt_list.size(); ++prompt_index) {
            auto& prompt = prompt_list[prompt_index];
            if(prompt.type() != detect::Sam3PromptType::boxes) {
                continue;
            }

            auto& boxes = prompt.boxes();
            for(size_t box_index = 0; box_index < boxes.size(); ++box_index) {
                if(make_prompt_object_id(frame_it->first, prompt_index, box_index) != object_id) {
                    continue;
                }

                if(boxes.size() == 1u) {
                    prompt_list.erase(prompt_list.begin() + prompt_index);
                } else {
                    boxes.erase(boxes.begin() + box_index);
                }

                if(prompt_list.empty()) {
                    prompts_by_frame.erase(frame_it);
                }
                return true;
            }
        }
    }

    return false;
}

detect::Sam3PromptsPerImage resolve_prompts_for_input(
  const detect::YoloInput& input,
  const std::optional<detect::Sam3Prompts>& prompts_by_frame)
{
    detect::Sam3PromptsPerImage resolved;
    const auto image_count = input.images().size();
    resolved.resize(image_count);

    for(size_t image_idx = 0; image_idx < image_count; ++image_idx) {
        auto& image_prompts = resolved[image_idx];
        const auto& tile = input.images().at(image_idx);
        const auto& geometry = tile.geometry;
        const double model_width = tile.image->cols;
        const double model_height = tile.image->rows;
        const auto [full_width, full_height] = source_extent_for(input.images(), tile.orig_id);

        const auto frame_key = Frame_t(tile.orig_id);
        const auto materialized = materialize_sam3_prompt_state(frame_key, prompts_by_frame);
        const auto flattened = flatten_sam3_prompt_state(materialized);
        append_normalized_prompt_list(
            image_prompts,
            flattened,
            full_width,
            full_height,
            model_width,
            model_height,
            geometry);
    }

    return resolved;
}

detect::Sam3PromptsPerImage resolve_prompts_for_tile(
  const TileImage& tile,
  const std::optional<detect::Sam3Prompts>& prompts_by_frame)
{
    detect::Sam3PromptsPerImage resolved;
    const auto image_count = tile.images.size();
    resolved.resize(image_count);

    if(tile.images.empty())
        return resolved;
    const Frame_t frame_key(tile.images.front().orig_id);
    const auto materialized = materialize_sam3_prompt_state(frame_key, prompts_by_frame);
    const auto flattened = flatten_sam3_prompt_state(materialized);

    double full_width = 1.0;
    double full_height = 1.0;
    for(const auto& item : tile.images) {
        const auto& region = item.geometry.source_region;
        full_width = std::max(full_width, double(region.x + region.width));
        full_height = std::max(full_height, double(region.y + region.height));
    }
    for(size_t image_idx = 0; image_idx < image_count; ++image_idx) {
        auto& image_prompts = resolved[image_idx];
        const auto& entry = tile.images[image_idx];
        const auto& image = entry.image;
        const auto& geometry = entry.geometry;
        const double model_width = image ? std::max(1.0, double(image->cols)) : 1.0;
        const double model_height = image ? std::max(1.0, double(image->rows)) : 1.0;
        append_normalized_prompt_list(
            image_prompts,
            flattened,
            full_width,
            full_height,
            model_width,
            model_height,
            geometry);
    }

    return resolved;
}

} // namespace track
