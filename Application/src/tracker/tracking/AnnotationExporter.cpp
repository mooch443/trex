#include "AnnotationExporter.h"
#include <misc/Path.h>
#include <video/VideoSource.h>
#include <thirdparty/fkYAML/node.hpp>
#include <core/DetectionTypes.h>
#include <misc/zipper.h>
#include <tracking/ImageExtractor.h>
#include <core/FrameTags.h>
#include <tracking/IndividualManager.h>
#include <core/idx_t.h>
#include <file/DataLocation.h>
#include <misc/cnpy_wrapper.h>

namespace track::annotation_export {

// a set of tags that were annotated on the same object
// in the same frame in the video. so we have to merge some stuff from track_frame_tags
struct Tags {
    std::optional<uint64_t> id; /// will be initialized later
    std::optional<uint64_t> source_tracklet; /// this should hold a tracklet this source frame + fdx produces
    std::optional<Range<Frame_t>> source_tracklet_range;
    track::Idx_t fdx;
    Frame_t source;
    std::set<FrameTag> tags;
    
    std::string toStr() const {
        return "<"+source.toStr() + "," + fdx.toStr() + "," + Meta::toStr(source_tracklet) + "," + Meta::toStr(tags) +">";
    }
    glz::generic to_json() const {
        glz::generic j;
        j["id"] = id ? glz::generic(*id) : glz::generic();
        j["source_tracklet"] = source_tracklet ? glz::generic(*source_tracklet) : glz::generic();
        j["source_tracklet_range"] = source_tracklet_range ? glz::generic({source_tracklet_range->start.get(), source_tracklet_range->end.get()}) : glz::generic();
        j["fdx"] = fdx.get();
        j["source"] = source.get();
        std::vector<glz::generic> tag_jsons;
        for(const auto& tag : tags)
            tag_jsons.emplace_back(tag.to_json());
        j["tags"] = std::move(tag_jsons);
        return j;
    }
    
    auto operator<=>(const Tags&) const = default;
};

struct CustomAcceptedQuery : public extract::AcceptedQuery {
    std::set<Tags> tags;
    std::map<track::Idx_t, uint64_t> frame_tracklet_ids;
};


struct Metadata {
    std::string path;
    uint32_t width;
    uint32_t height;
    uint8_t channels;
    std::string encoding;
    std::set<std::string_view> tag_names;
    glz::generic meta_tags_json;
};

}

namespace track::detect::annotation_export {

namespace dataset = track::detect::annotation_dataset;

namespace {

using namespace cmn;
using YamlNode = fkyaml::node;

constexpr std::string_view kSplitDir = "train";
constexpr std::string_view kImagesDir = "images";
constexpr std::string_view kLabelsDir = "labels";

Bounds annotation_bounds(const Annotation& annotation, const std::vector<Vec2>& points) {
    if(points.empty())
        throw std::invalid_argument("Annotation has no points.");

    // Missing pose slots do not contribute to bounds; labeled hidden points do.
    const bool skip_invalid = annotation.type == AnnotationType::POSE;

    std::optional<float> min_x, min_y, max_x, max_y;
    for(size_t i = 0; i < points.size(); ++i) {
        const auto& point = points.at(i);
        if(skip_invalid && !annotation.points.at(i).valid())
            continue;
        min_x = min_x ? std::min<float>(*min_x, point.x) : float(point.x);
        min_y = min_y ? std::min<float>(*min_y, point.y) : float(point.y);
        max_x = max_x ? std::max<float>(*max_x, point.x) : float(point.x);
        max_y = max_y ? std::max<float>(*max_y, point.y) : float(point.y);
    }

    if(!min_x)
        throw std::invalid_argument("POSE annotation has no valid keypoints.");

    return Bounds(*min_x, *min_y, *max_x - *min_x, *max_y - *min_y);
}

void validate_point(const Annotation::Point_t& point, const Size2& image_size, AnnotationType type) {
    // Pixel locations exclude the outer image boundary; geometric corners may lie on it.
    const bool pixel = type == AnnotationType::POINT || type == AnnotationType::POSE;
    if(point.x() > image_size.width || point.y() > image_size.height
       || (pixel && (point.x() == image_size.width || point.y() == image_size.height)))
        throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("Annotation point ", point, " is out of image bounds ", image_size, "."));
}

std::vector<Vec2> export_geometry(const Annotation& annotation, const Size2& image_size, const std::vector<std::string>& keypoint_names) {
    if(!std::isfinite(image_size.width) || !std::isfinite(image_size.height)
       || image_size.width <= 0 || image_size.height <= 0)
        throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("Image size must be positive, got ", image_size, "."));

    switch(annotation.type) {
        case AnnotationType::EMPTY:
            if(!annotation.points.empty())
                throw std::invalid_argument("EMPTY marks a whole frame and cannot contain points.");
            return {};
        case AnnotationType::BOX:
            if(annotation.points.size() < 2u)
                throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("BOX annotation needs at least 2 points, got ", annotation.points.size(), "."));
            break;
        case AnnotationType::SEGMENTATION:
            if(annotation.points.size() < 3)
                throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("SEGMENTATION annotation needs at least 3 points, got ", annotation.points.size(), "."));
            break;
        case AnnotationType::POSE:
            if(annotation.points.empty())
                throw std::invalid_argument("POSE annotation needs at least one point.");
            if(annotation.points.size() > keypoint_names.size())
                throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("POSE annotation has ", annotation.points.size(), " points, but the keypoint schema has only ", keypoint_names.size(), " names."));
            break;
        case AnnotationType::OBB:
            if(annotation.points.size() != 4u)
                throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("OBB annotation needs exactly 4 corners, got ", annotation.points.size(), "."));
            break;
        case AnnotationType::POINT:
            if(annotation.points.size() != 1u)
                throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("POINT annotation needs exactly one point, got ", annotation.points.size(), "."));
            break;
    }

    for(const auto& point : annotation.points)
        validate_point(point, image_size, annotation.type);

    std::vector<Vec2> points(annotation.points.begin(), annotation.points.end());
    if(annotation.type == AnnotationType::SEGMENTATION || annotation.type == AnnotationType::OBB) {
        points.erase(std::unique(points.begin(), points.end()), points.end());
        if(points.size() > 1 && points.front() == points.back())
            points.pop_back();
        auto hull = poly_convex_hull(&points);
        if(!hull)
            throw std::invalid_argument("Annotation needs at least three distinct, non-collinear points.");

        if(annotation.type == AnnotationType::OBB) {
            // Keep existing rectangles and their corner order; edited corners
            // use the same minimum-area fit as OBB creation, at float precision.
            bool rectangle = points.size() == 4;
            for(size_t i = 0; rectangle && i < points.size(); ++i) {
                const auto a = points[(i + 1) % 4] - points[i];
                const auto b = points[(i + 2) % 4] - points[(i + 1) % 4];
                rectangle = double(a.x) * b.x + double(a.y) * b.y == 0;
            }
            if(!rectangle) {
                std::vector<cv::Point2f> converted;
                for(const auto& point : *hull)
                    converted.emplace_back(point.x, point.y);
                cv::Point2f corners[4];
                cv::minAreaRect(converted).points(corners);
                points.clear();
                const float tolerance = 8.f * std::numeric_limits<float>::epsilon()
                                      * std::max(image_size.width, image_size.height);
                for(const auto& corner : corners) {
                    if(!std::isfinite(corner.x) || !std::isfinite(corner.y)
                       || corner.x < -tolerance || corner.y < -tolerance
                       || corner.x > image_size.width + tolerance || corner.y > image_size.height + tolerance)
                        throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("Fitted OBB extends outside image bounds ", image_size, "."));
                    points.emplace_back(std::clamp(corner.x, 0.f, image_size.width),
                                        std::clamp(corner.y, 0.f, image_size.height));
                }
            }
        } else {
            // Preserve simple polygons, including concave imported masks. Only
            // intersecting or overlapping edges require the creation-time hull.
            auto orientation = [](const Vec2& a, const Vec2& b, const Vec2& c) {
                return double(b.x - a.x) * (c.y - a.y) - double(b.y - a.y) * (c.x - a.x);
            };
            bool simple = true;
            for(size_t i = 0; simple && i < points.size(); ++i) {
                const auto& a = points[i];
                const auto& b = points[(i + 1) % points.size()];
                for(size_t j = i + 1; j < points.size(); ++j) {
                    if(j == i + 1 || (i == 0 && j + 1 == points.size()))
                        continue;
                    const auto& c = points[j];
                    const auto& d = points[(j + 1) % points.size()];
                    if(std::max(a.x, b.x) < std::min(c.x, d.x) || std::max(c.x, d.x) < std::min(a.x, b.x)
                       || std::max(a.y, b.y) < std::min(c.y, d.y) || std::max(c.y, d.y) < std::min(a.y, b.y))
                        continue;
                    if(orientation(a, b, c) * orientation(a, b, d) <= 0
                       && orientation(c, d, a) * orientation(c, d, b) <= 0)
                    {
                        simple = false;
                        break;
                    }
                }
            }
            if(!simple)
                points = std::move(*hull);
        }
    }

    const auto bounds = annotation_bounds(annotation, points);
    if(annotation.type == AnnotationType::BOX && (bounds.width <= 0 || bounds.height <= 0))
        throw std::invalid_argument("BOX annotation needs positive width and height.");
    return points;
}

float point_radius(int clid, const std::map<int, float>& radii, float fallback) {
    auto it = radii.find(clid);
    const float radius = it == radii.end() ? fallback : it->second;
    if(!std::isfinite(radius) || radius <= 0.f)
        throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("POINT class ", clid, " requires a positive finite radius, got ", radius, "."));
    return radius;
}

void validate_keypoint_names(const std::vector<std::string>& names) {
    std::set<std::string> seen;
    for(const auto& name : names) {
        if(name.empty())
            throw std::invalid_argument("Keypoint names cannot be empty.");
        if(!seen.insert(name).second)
            throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("Duplicate keypoint name ", name, "."));
    }
}

std::vector<Frame_t> annotated_frames(const AnnotationMap& annotations) {
    std::vector<Frame_t> frames;
    frames.reserve(annotations.size());
    for(const auto& [frame, frame_annotations] : annotations) {
        if(frame.valid() && !frame_annotations.empty())
            frames.push_back(frame);
    }
    return frames;
}

size_t background_count(size_t annotated_count, float percent) {
    if(percent <= 0.f || annotated_count == 0)
        return 0;
    return narrow_cast<size_t>(std::round(float(annotated_count) * percent / 100.f));
}

file::Path coco_image_path(const file::PathArray& source, const file::Path& root, Frame_t frame) {
    return root / kSplitDir / (frame_stem(source, frame) + ".jpg");
}

file::Path yolo_image_path(const file::PathArray& source, const file::Path& root, Frame_t frame) {
    return root / kSplitDir / kImagesDir / (frame_stem(source, frame) + ".jpg");
}

file::Path yolo_label_path(const file::PathArray& source, const file::Path& root, Frame_t frame) {
    return root / kSplitDir / kLabelsDir / (frame_stem(source, frame) + ".txt");
}

void write_text(const file::Path& path, const std::string& text) {
    auto f = path.fopen("wb");
    if(!f)
        throw cmn::UtilsException(cmn::format<cmn::FormatterType::NONE>("Cannot open ", path, " for writing."));
    if(!text.empty())
        f.write(text.data(), text.size());
}

Frame_t exported_source_index(Frame_t frame, const Options& options) {
    if(options.source_start)
        return Frame_t(frame.get() + options.source_start->get());
    return frame;
}

std::string export_video_source(const Options& options, const file::PathArray& files) {
    if(!options.video_source_basename.empty())
        return file::Path(options.video_source_basename).filename();
    return file::Path(file::find_basename(files)).filename();
}

void ensure_folder(const file::Path& path) {
    if(!path.create_folder())
        throw cmn::UtilsException(cmn::format<cmn::FormatterType::NONE>("Cannot create folder ", path, "."));
}

void validate_source_paths(const file::PathArray& source) {
    if(source.empty())
        throw cmn::UtilsException("Cannot export annotations: source is empty.");

    for(const auto& path : source) {
        if(path.empty() || !path.exists())
            throw cmn::UtilsException(cmn::format<cmn::FormatterType::NONE>("Cannot open source file ", path, "."));
    }
}

void write_jpeg(VideoSource& source, Frame_t frame, const file::Path& path, int quality) {
    cv::Mat input;
    if(!source.frame(frame, input))
        throw cmn::UtilsException(cmn::format<cmn::FormatterType::NONE>("Cannot retrieve frame ", frame, " from ", source, "."));
    if(input.empty())
        throw cmn::UtilsException(cmn::format<cmn::FormatterType::NONE>("Frame ", frame, " from ", source, " is empty."));

    cv::Mat output;
    if(input.channels() == 4)
        cv::cvtColor(input, output, cv::COLOR_RGBA2BGR);
    else if(input.channels() == 3)
        cv::cvtColor(input, output, cv::COLOR_RGB2BGR);
    else
        output = input;

    if(!cv::imwrite(path.str(), output, {cv::IMWRITE_JPEG_QUALITY, quality}))
        throw cmn::UtilsException(cmn::format<cmn::FormatterType::NONE>("Cannot write image ", path, "."));
}

std::string yolo_bbox(const Bounds& bounds, const Size2& image_size) {
    const float cx = (bounds.x + bounds.width * 0.5f) / image_size.width;
    const float cy = (bounds.y + bounds.height * 0.5f) / image_size.height;
    const float width = bounds.width / image_size.width;
    const float height = bounds.height / image_size.height;
    return Meta::toStr(cx) + " " + Meta::toStr(cy) + " " + Meta::toStr(width) + " " + Meta::toStr(height);
}

std::vector<glz::generic> bbox_json(const Bounds& bounds) {
    return {
        glz::generic(bounds.x),
        glz::generic(bounds.y),
        glz::generic(bounds.width),
        glz::generic(bounds.height)
    };
}

std::vector<glz::generic> segmentation_json(const std::vector<Vec2>& points) {
    std::vector<glz::generic> polygon;
    polygon.reserve(points.size() * 2);
    for(const auto& point : points) {
        polygon.emplace_back(point.x);
        polygon.emplace_back(point.y);
    }
    return {glz::generic(polygon)};
}

std::set<uint16_t> class_ids(const AnnotationMap& annotations) {
    std::set<uint16_t> ids;
    for(const auto& [frame, frame_annotations] : annotations) {
        (void)frame;
        for(const auto& annotation : frame_annotations) {
            if(annotation.type != AnnotationType::EMPTY)
                ids.insert(annotation.clid);
        }
    }
    return ids;
}

void append_yolo_metadata(YamlNode& yaml, const AnnotationMap& annotations, const std::vector<std::string>& keypoint_names, const Options& options) {
    auto ids = class_ids(annotations);

    auto names = YamlNode::mapping();
    auto map = track::detect::yolo::names::get_map();
    size_t nc = 0;
    
    for(const auto& [id, name] : map) {
        (void)name;
        ids.insert(id);
    }
    for(auto id : ids) {
        if(map.contains(id)) {
            names[narrow_cast<int64_t>(id)] = std::string(map.at(id));
        } else {
            names[narrow_cast<int64_t>(id)] = "class_" + Meta::toStr(id);
        }
        nc = max(narrow_cast<size_t>(id) + 1, nc);
    }

    for(size_t id = 0; id < nc; ++id) {
        const auto key = narrow_cast<int64_t>(id);
        if(not names.contains(key))
            names[key] = "class_" + Meta::toStr(id);
    }

    yaml["nc"] = nc;
    yaml["names"] = std::move(names);
    switch(options.detect_format) {
        case ObjectDetectionFormat::boxes: yaml["task"] = "detect"; break;
        case ObjectDetectionFormat::masks: yaml["task"] = "segment"; break;
        case ObjectDetectionFormat::poses: yaml["task"] = "pose"; break;
        case ObjectDetectionFormat::obb: yaml["task"] = "obb"; break;
        case ObjectDetectionFormat::points: yaml["task"] = "locate"; break;
        case ObjectDetectionFormat::none: break;
    }
    if(options.detect_format == ObjectDetectionFormat::points) {
        auto radii = YamlNode::mapping();
        for(int clid : ids) {
            radii[clid] = point_radius(clid, options.point_radii, options.fallback_point_radius);
        }
        yaml["radii"] = std::move(radii);
    }
    if(options.detect_format == ObjectDetectionFormat::poses && !keypoint_names.empty()) {
        auto kpt_shape = YamlNode::sequence();
        kpt_shape.as_seq().emplace_back(narrow_cast<int64_t>(keypoint_names.size()));
        kpt_shape.as_seq().emplace_back(int64_t(3));
        yaml["kpt_shape"] = std::move(kpt_shape);
        auto keypoints = YamlNode::sequence();
        for(const auto& name : keypoint_names)
            keypoints.as_seq().emplace_back(name);
        yaml["keypoint_names"] = std::move(keypoints);
    }
}

}

}

namespace track::annotation_export {

void export_tag_annotations(TagDatasetConfig config) {
    /// there are two types of annotations inside `track_frame_tags`:
    ///     1. full-frame classification annotations
    ///     2. localized annotations of behavior / some text label
    /// these can be turned into:
    ///     1. YOLO classification dataset
    ///     2. overlapping, multi-label localized annotations
    ///
    /// first case is clear.
    /// second case might require more thought. we can export surrounding frames as well, as a window for
    /// training video-aware setups. "spatial-temporal action localization" is what this is called.
    /// or a "tube" across time (tracklet/tubelet).
    ///
    /// The exported dataset consists of independent labeled training instances.
    ///
    /// Each instance contains:
    ///     - a temporal window of tracklet images centered around the labeled frame(s),
    ///       configured by `track_behavior_window(uint)` and subsampled by
    ///       `track_behavior_window_step(uint)`
    ///     - source metadata (individual id, source frame start/end, etc.),
    ///       primarily for debugging and provenance
    ///     - per-frame positions and optional derived metrics (e.g. motion or
    ///       neighbor-related features)
    ///     - one or more behavior labels together with their temporal range within
    ///       the exported window (approximate ranges may later be converted into
    ///       soft targets, e.g. Gaussian-distributed temporal labels)
    ///
    /// Each exported instance is self-contained and independent of all others.
    ///
    /// If the same label occurs for the same individual again within the `track_behavior_window`,
    /// we should merge them.
    ///
    /// We should always export both dataset types, whenever there is data to support them.
    /// Otherwise they are omitted. Terminal should state as much.
    
    auto track_frame_tags = READ_SETTING_WITH_DEFAULT(track_frame_tags, track::FrameTags{});
    const auto track_behavior_window = READ_SETTING_WITH_DEFAULT(track_behavior_window, uchar(0));
    const auto track_behavior_window_step = READ_SETTING_WITH_DEFAULT(track_behavior_window_step, uchar(1));
    
    Print("* original ", extract_keys(track_frame_tags));
    
    /// a collection of tags associated with a frame range
    /// each range will be associated with a number of tags (or at least one)
    /// and each of them has a natural center, fdx, and tracklet id.
    std::vector<std::tuple<Range<Frame_t>, std::vector<Tags>>> ranges;
    
    /// go through manual annotations and add them to the ranges
    /// we assume that `track_frame_tags` iteration is ordered
    static_assert(is_ordered_map<decltype(track_frame_tags)>,
                    "Has to be an ordered map to work with this.");
    
    for(const auto &[frame, tags] : track_frame_tags) {
        const Range<Frame_t> range{
            frame.try_sub(Frame_t(track_behavior_window)),
            frame + Frame_t(track_behavior_window) + 1_f
        };
        std::vector<Tags> collections;
        
        auto copy = tags;
        while(not copy.empty()) {
            auto tag = *copy.begin();
            copy.erase(copy.begin());
            
            if(not tag.has_location()
               && not tag.has_identity())
            {
                Print("Tag ", tag, " is a global tag and will not be exported here.");
                continue;
            }

            Tags collection{
                .fdx = {},
                .source = frame,
                .tags = {tag}
            };

            for(auto it = copy.begin(); it != copy.end();) {
                if(tag.has_identity() && it->has_identity()
                    && it->get_identity() == tag.get_identity()) 
                {
                    Print("Merging identical tags ", tag, " and ", *it, " because they have the same identity.");
                    collection.tags.insert(*it);
                    it = copy.erase(it);
                } else if(it->has_location() && tag.has_location()
                            && it->get_location().overlaps(tag.get_location()))
                {
                    Print("Merging overlapping tags ", tag, " and ", *it, " because they have overlapping locations.");
                    collection.tags.insert(*it);
                    it = copy.erase(it);
                } else {
                    ++it;
                }
            }

            collections.push_back(std::move(collection));
        }

        if(collections.empty())
            continue;
        ranges.emplace_back(range, std::move(collections));
    }
    
    {
        std::vector<Range<Frame_t>> keys;
        for(auto &[range, tags] : ranges)
            keys.push_back(range);
        Print("* pre-merged ranges ", keys);
    }
    
    /// try to merge consecutive ranges
    for(size_t i = 0; i + 1 < ranges.size();) {
        auto& [range, tags] = ranges.at(i);
        auto&& [next, next_tags] = ranges.at(i + 1);
        
        if(range.overlaps(next)) {
            // have to merge them
            range.end = next.end;
            tags.insert(tags.end(), next_tags.begin(), next_tags.end());
            ranges.erase(ranges.begin() + (i + 1));
        } else
            ++i;
    }
    
    {
        std::vector<Range<Frame_t>> keys;
        for(auto &[range, tags] : ranges)
            keys.push_back(range);
        Print("* merged ranges ", keys);
    }
    
    /// a long list of all tracklets by all individuals
    /// (arbitrary but consistent ordering -> only appending)
    std::vector<const track::TrackletInformation*> collected_tracklets;
    auto insert_tracklet_id = [&](const track::TrackletInformation* ptr) -> uint64_t {
        if(auto it = std::find(collected_tracklets.begin(), collected_tracklets.end(), ptr);
           it == collected_tracklets.end())
        {
            it = collected_tracklets.insert(collected_tracklets.end(), ptr);
            assert(std::distance(collected_tracklets.begin(), it) == int64_t(collected_tracklets.size()) - 1);
            return std::distance(collected_tracklets.begin(), it);
        } else {
            return std::distance(collected_tracklets.begin(), it);
        }
    };
    
    /// go through all the merged ranges and update the fdx
    /// they belong to if available:
    for(auto &[range, tags_collection] : ranges) {
        for(auto &coll : tags_collection) {
            track::IndividualManager::transform_all([source_frame = coll.source, &coll, &insert_tracklet_id]
                        (track::Idx_t fdx, const Individual* fish)
            {
                auto result = fish->find_tracklet_exact(source_frame);
                if(not result)
                    return;
                
                auto [basic, tracklet] = result.value();
                if(not tracklet) {
                    FormatError("Tracklet not found for ", fdx, " at ", source_frame, ".");
                    return;
                }
                
                for(auto &tag : coll.tags) {
                    if(tag.has_identity()) {
                        if(auto bid = pv::bid(tag.get_identity());
                           basic->blob.blob_id() == bid)
                        {
                            if(coll.fdx.valid()
                               && coll.fdx != fdx)
                            {
                                FormatWarning("Multiple individuals assigned to ", tag, ": ", coll.fdx, " and ", fdx);
                            } else {
                                coll.fdx = fdx;
                                coll.source_tracklet = insert_tracklet_id(tracklet);
                                coll.source_tracklet_range = tracklet->range;
                            }
                        }
                        
                    } else if(tag.has_location()) {
                        if(auto bds = tag.get_location();
                           bds.contains(basic->centroid.pos<Units::PX_AND_SECONDS>()))
                        {
                            if(coll.fdx.valid()
                               && coll.fdx != fdx)
                            {
                                FormatWarning("Multiple individuals assigned to ", tag, ": ", coll.fdx, " and ", fdx);
                            } else {
                                coll.fdx = fdx;
                                coll.source_tracklet = insert_tracklet_id(tracklet);
                                coll.source_tracklet_range = tracklet->range;
                            }
                        }
                    }
                }
            });
        }
    }
    
    std::unordered_map<Frame_t, std::vector<Tags>> without_fdx;
    std::unordered_map<Frame_t, std::vector<Tags>> without_tracklet;
    
    uint64_t coll_id = 0;
    
    std::vector<Tags> meta_tags;
    for(auto& [range, collection] : ranges) {
        for(auto &coll : collection) {
            if(not coll.fdx.valid())
                without_fdx[coll.source].push_back(coll);
            if(not coll.source_tracklet.has_value())
                without_tracklet[coll.source].push_back(coll);
            coll.id = coll_id++;
            meta_tags.push_back(coll);
        }
    }

    glz::generic meta_tag_json = cvt2json(meta_tags);
    
    if(not without_fdx.empty())
        Print("* did not find fdx for ", without_fdx, ". these are likely global properties or SpatialTags - exporting arbitrary crops from the video is not supported yet :(");
    if(not without_tracklet.empty())
        Print("* did not find source_tracklet for ", without_tracklet, " (these are likely global properties)");
    
    using namespace extract;
    uint8_t max_threads = 5u;
    const auto meta_encoding = Background::meta_encoding();
    extract::Settings settings{
        .flags = (uint32_t)Flag::None,
        .max_size_bytes = uint64_t((double)READ_SETTING_WITH_DEFAULT(gpu_max_cache, float(2)) * 1000.0 * 1000.0 * 1000.0 / double(max_threads)),
        .image_size = READ_SETTING(individual_image_size, Size2),
        .channels = uint8_t(required_image_channels(meta_encoding)),
        .num_threads = max_threads,
        .normalization = default_config::valid_individual_image_normalization()
    };
    
    auto data_prefix = READ_SETTING(data_prefix, file::Path);
    auto fishdata = file::DataLocation::parse("output", data_prefix.empty() ? file::Path(".") : data_prefix);
    const auto annotation_export_output_path = READ_SETTING_WITH_DEFAULT(annotation_export_output_path, std::optional<file::Path>{});
    if(annotation_export_output_path
       && not annotation_export_output_path->empty())
    {
        fishdata = annotation_export_output_path->is_absolute()
            ? *annotation_export_output_path
            : file::DataLocation::parse("output", *annotation_export_output_path);
    }
    if(not fishdata.exists())
        if(not fishdata.create_folder())
            throw cmn::UtilsException(cmn::format<cmn::FormatterType::NONE>("Cannot create folder ",fishdata.str()," for saving fishdata."));
    
    file::Path input = READ_SETTING(filename, file::Filename).path();
    if(input.has_extension("pv"))
        input = input.remove_extension();
    
    std::string filename = input.str();
    file::Path output_image_path{ fishdata / (filename + "_behaviordata") };
    
    std::mutex index_mutex;
    size_t index{0u};
    size_t current_written{0u};
    
    const auto unique = track_frame_tags.unique();
    
    /// will be filled up to 2GB
    /// then written
    /// then cleared again
    std::vector<uchar> images;
    std::vector<uint32_t> ids;
    std::vector<uint32_t> frames;
    std::vector<uint32_t> bids;
    std::vector<uint64_t> frame_tracklet_ids;
    
    std::vector<size_t> tag_offsets{0u};
    std::vector<uint64_t> tags;
    
    /// write one package
    auto write_npz_file = [&]() {
        if(images.empty())
            return; /// empty??
        
        auto path = file::Path(output_image_path.str() + "_" + Meta::toStr(index) + ".npz");
        
        npz_save(path.str(), "images", images.data(), std::vector<size_t>{
            ids.size(), /// some size that is equivalent to the entries 1:1
            narrow_cast<size_t>(settings.image_size.height),
            narrow_cast<size_t>(settings.image_size.width),
            narrow_cast<size_t>(settings.channels)
        }, "w");
        npz_save(path.str(), "ids", ids, "a");
        npz_save(path.str(), "frames", frames, "a");
        npz_save(path.str(), "bids", bids, "a");
        npz_save(path.str(), "frame_tracklet_ids", frame_tracklet_ids, "a");
        npz_save(path.str(), "tag_offsets", tag_offsets, "a");
        npz_save(path.str(), "tag_idx", tags, "a");
        
        Metadata metadata{
            .path = input.str(),
            .width = uint32_t(settings.image_size.width),
            .height = uint32_t(settings.image_size.height),
            .channels = settings.channels,
            .encoding = (std::string)Background::meta_encoding().name(),
            .tag_names = unique,
            .meta_tags_json = std::move(meta_tag_json)
        };
        
        std::string json;
        auto error = glz::write_json(metadata, json);
        if (error) {
            RuntimeError(
                "Failed to serialize video metadata: ",
                no_quotes(glz::format_error(error, json))
            );
        }
        npz_save(path.str(), "metadata", json.data(), std::vector<size_t>{json.size()}, "a");
        
        Print("ImageExtractor has ", ids.size(), ", written ", FileSize(current_written), " => ", path);
        
        ++index;
        current_written = 0;
        
        images.clear();
        ids.clear();
        tags.clear();
        bids.clear();
        frame_tracklet_ids.clear();
        
        tag_offsets.clear();
        /// start at zero
        tag_offsets.push_back(0);
    };
    
    ImageExtractor e{
        std::shared_ptr{config.video_file},
        *config.tracker,
        [&](const Query& q)->std::unique_ptr<AcceptedQuery> {
            /// selector
            std::map<track::Idx_t, uint64_t> frame_tracklet_ids;
            IndividualManager::transform_all([&](Idx_t fdx, Individual *fish) {
                auto result = fish->find_tracklet_exact(q.basic->frame);
                if(result)
                    frame_tracklet_ids[fdx] = insert_tracklet_id(result->second);
            });
            
            for(auto& [range, collection] : ranges) {
                if(not range.contains(q.basic->frame))
                    continue;
                
                std::set<Tags> tags;
                for(auto &coll : collection) {
                    if(coll.fdx.valid()
                        && coll.fdx == q.fdx)
                    {
                        tags.insert(coll);
                        //return std::make_unique<CustomAcceptedQuery>(coll.source_tracklet, coll.source_tracklet_range, q.fdx, coll.source, coll.tags);
                    } else {
                        for(auto &tag : coll.tags) {
                            if(tag.has_identity()) {
                                if(auto bdx = pv::bid(tag.get_identity());
                                   bdx == q.basic->blob.blob_id()
                                   || bdx == q.basic->blob.parent_id)
                                {
                                    tags.insert(coll);
                                    break;
                                    //return std::make_unique<CustomAcceptedQuery>(coll.source_tracklet, coll.source_tracklet_range, q.fdx, coll.source, coll.tags);
                                }
                                
                            } else if(tag.has_location()) {
                                if(auto bds = tag.get_location();
                                   bds.contains(q.basic->centroid.pos<Units::PX_AND_SECONDS>()))
                                {
                                    //return std::make_unique<CustomAcceptedQuery>(coll.source_tracklet, coll.source_tracklet_range, q.fdx, coll.source, coll.tags);
                                    tags.insert(coll);
                                    break;
                                }
                            }
                        }
                    }
                }
                
                if(not tags.empty()) {
                    return std::unique_ptr<CustomAcceptedQuery>(new CustomAcceptedQuery{
                        .tags = std::move(tags),
                        .frame_tracklet_ids = std::move(frame_tracklet_ids)
                    });
                }
            }
            return nullptr;
        },
        [&](std::vector<Result>&& results) {
            /// actual saving to npz-ready data is happening here for each chunk
            size_t current_size = results.size() * narrow_cast<size_t>(settings.image_size.height) * narrow_cast<size_t>(settings.image_size.width) * narrow_cast<size_t>(settings.channels);
            
            std::unique_lock guard{index_mutex};
            if(current_written + current_size >= 2u * 1000u * 1000u * 1000u * 1000u) {
                write_npz_file();
            }
            
            /// append our current arrays
            current_written += current_size;
            
            // partial_apply (chunked results)
            images.reserve(images.size() + results.size()
                                            * narrow_cast<size_t>(settings.image_size.width)
                                            * narrow_cast<size_t>(settings.image_size.height)
                                            * narrow_cast<size_t>(settings.channels));
            ids.reserve(ids.size() + results.size());
            frames.reserve(frames.size() + results.size());
            bids.reserve(bids.size() + results.size());
            frame_tracklet_ids.reserve(frame_tracklet_ids.size() + results.size());
            
            tag_offsets.reserve(tag_offsets.size() + results.size());
            tags.reserve(tags.size() + results.size());
            
            for (auto &r : results) {
                /// save image-centric information
                assert(r.frame.valid());
                ids.push_back(r.fdx.get());
                bids.push_back((uint32_t)r.bdx);
                frames.push_back(r.frame.get());
                
                auto query = static_cast<const CustomAcceptedQuery*>(r.query.get());
                //qids.push_back(query->id);
                
                if(auto it = query->frame_tracklet_ids.find(r.fdx);
                   it != query->frame_tracklet_ids.end())
                {
                    frame_tracklet_ids.push_back(it->second);
                } else {
                    frame_tracklet_ids.push_back(uint64_t(-1));
                }
                
                for(const Tags& coll : query->tags) {
                    if(coll.tags.empty())
                        FormatWarning("Tags empty for source:", coll.source, " at ", r.frame);
                    tags.push_back(coll.id.value());
                }
                
                tag_offsets.push_back(tags.size());
                
                assert(r.image->cols == settings.image_size.width);
                assert(r.image->size() == narrow_cast<size_t>(settings.image_size.width)
                                          * narrow_cast<size_t>(settings.image_size.height)
                                          * narrow_cast<size_t>(settings.channels));
                
                images.insert(images.end(), (const uchar*)r.image->data(), (const uchar*)r.image->data() + r.image->size());
            }
        },
        [&](auto extractor, double percent, bool finished) {
            // callback
            if(finished) {
                std::unique_lock guard{index_mutex};
                write_npz_file();
                
                Print("[Apply] All done extracting. Overall pushed ", extractor->pushed_items());
                
            } else {
                Print("[Apply] Percent: ", percent * 100, "%");
            }
        },
        std::move(settings)
    };
    
    e.future().get();
    Print("Done");
}

}

namespace track::detect::annotation_export {

std::string frame_stem(const file::PathArray& source, Frame_t frame) {
    auto basename = file::Path(file::find_basename(source)).filename();
    
    std::ostringstream ss;
    if(not basename.empty())
        ss << basename << "_";
    
    ss << "frame_" << std::setw(6) << std::setfill('0') << frame.get();
    
    return ss.str();
}

namespace {

std::string yolo_frame_mapping_image_path(const file::PathArray& video, Frame_t frame) {
    return (file::Path(std::string(kSplitDir)) / kImagesDir / (frame_stem(video, frame) + ".jpg")).str();
}

std::string coco_frame_mapping_image_path(const file::PathArray& video, Frame_t frame) {
    return (file::Path(std::string(kSplitDir)) / (frame_stem(video, frame) + ".jpg")).str();
}

std::string build_frame_mapping_csv(const Options& options, const file::PathArray& files, const std::vector<Frame_t>& image_frames) {
    std::string text = "image,video_source,source_index\n";
    const auto video_source = export_video_source(options, files);
    for(const auto& frame : image_frames) {
        text += (options.format == annotation_dataset::format_t::yolo
                 ? yolo_frame_mapping_image_path(files, frame)
                 : coco_frame_mapping_image_path(files, frame))
              + ","
              + video_source + ","
              + exported_source_index(frame, options).toStr() + "\n";
    }
    return text;
}

}

std::string build_frame_mapping_csv(const Options& options, const std::vector<Frame_t>& image_frames) {
    const auto files = file::DataLocation::parse("input", options.source);
    return build_frame_mapping_csv(options, files, image_frames);
}

std::vector<std::string> default_keypoint_names(const AnnotationMap& annotations, const std::map<size_t, std::string>& configured_names) {
    size_t max_points = 0;
    for(const auto& [frame, frame_annotations] : annotations) {
        (void)frame;
        for(const auto& annotation : frame_annotations) {
            if(annotation.type == AnnotationType::POSE)
                max_points = std::max(max_points, annotation.points.size());
        }
    }

    std::vector<std::string> names;
    names.reserve(max_points);
    for(size_t i = 0; i < max_points; ++i) {
        if(configured_names.contains(i) && !configured_names.at(i).empty())
            names.push_back(configured_names.at(i));
        else
            names.push_back("kp_" + Meta::toStr(i));
    }
    return names;
}

AnnotationMap select_annotations(const Options& options) {
    return filter_annotation_types(options.annotations,
        options.detect_format == ObjectDetectionFormat::boxes,
        options.detect_format == ObjectDetectionFormat::masks,
        options.detect_format == ObjectDetectionFormat::poses,
        options.detect_format == ObjectDetectionFormat::obb,
        options.detect_format == ObjectDetectionFormat::points);
}

Summary summarize(const Options& options, std::optional<Frame_t> source_length, std::optional<Size2> source_size) {
    const auto annotations = select_annotations(options);
    Summary summary{
        .format = options.format,
        .output_directory = options.output_directory,
        .annotated_frames = annotated_frames(annotations).size(),
        .counts = count_annotation_types(annotations),
        .keypoint_names = options.detect_format == ObjectDetectionFormat::poses ? options.keypoint_names : std::vector<std::string>{}
    };
    summary.background_frames = background_count(summary.annotated_frames, options.background_percent);
    summary.total_images = summary.annotated_frames + summary.background_frames;

    if(options.detect_format == ObjectDetectionFormat::none)
        summary.errors.emplace_back("Select detect_format before exporting annotations.");
    if(annotations.empty())
        summary.errors.emplace_back("No annotations match detect_format " + options.detect_format.str() + ".");
    if(options.output_directory.empty())
        summary.errors.emplace_back("Output dataset folder is empty.");
    if(options.background_percent < 0.f)
        summary.errors.emplace_back("Background percentage cannot be negative.");
    for(const auto& [frame, frame_annotations] : annotations) {
        if(!frame.valid() && !frame_annotations.empty())
            summary.errors.emplace_back("An annotated frame is invalid.");
    }

    if(summary.counts.poses > 0) {
        try {
            validate_keypoint_names(options.keypoint_names);
        } catch(const std::exception& e) {
            summary.errors.emplace_back(e.what());
        }
    }

    if(summary.counts.points > 0) {
        try {
            auto ids = class_ids(annotations);
            for(const auto& [id, name] : yolo::names::get_map()) {
                (void)name;
                ids.insert(id);
            }
            for(auto id : ids)
                (void)point_radius(id, options.point_radii, options.fallback_point_radius);
        } catch(const std::exception& e) {
            summary.errors.emplace_back(e.what());
        }
    }

    if(source_length) {
        for(const auto& frame : annotated_frames(annotations)) {
            if(!frame.valid())
                summary.errors.emplace_back("An annotated frame is invalid.");
            else if(frame >= *source_length)
                summary.errors.emplace_back("Annotated frame " + frame.toStr() + " is outside source length " + source_length->toStr() + ".");
        }
        const auto available_background = sample_background_frames(options.annotations, *source_length, std::numeric_limits<size_t>::max(), options.background_seed).size();
        if(summary.background_frames > available_background) {
            summary.warnings.emplace_back("Requested " + Meta::toStr(summary.background_frames) + " background frames, but only " + Meta::toStr(available_background) + " non-annotated frames are available.");
            summary.background_frames = available_background;
            summary.total_images = summary.annotated_frames + summary.background_frames;
        }
    }

    if(source_size) {
        for(const auto& [frame, frame_annotations] : annotations) {
            for(const auto& annotation : frame_annotations) {
                try {
                    (void)export_geometry(annotation, *source_size, options.keypoint_names);
                } catch(const std::exception& e) {
                    summary.errors.emplace_back("Frame " + frame.toStr() + ": " + e.what());
                }
            }
        }
    }

    return summary;
}

std::vector<Frame_t> sample_background_frames(const AnnotationMap& annotations, Frame_t source_length, size_t count, uint32_t seed) {
    std::set<Frame_t> annotated;
    for(const auto& [frame, frame_annotations] : annotations) {
        if(frame.valid() && !frame_annotations.empty())
            annotated.insert(frame);
    }

    std::vector<Frame_t> candidates;
    if(source_length.valid()) {
        for(Frame_t frame = 0_f; frame < source_length; ++frame) {
            if(!annotated.contains(frame))
                candidates.push_back(frame);
        }
    }

    std::mt19937 rng(seed);
    std::shuffle(candidates.begin(), candidates.end(), rng);
    if(count < candidates.size())
        candidates.resize(count);
    std::sort(candidates.begin(), candidates.end());
    return candidates;
}

std::string annotation_to_yolo([[maybe_unused]] const file::PathArray&, const Annotation& annotation, const Size2& image_size, const std::vector<std::string>& keypoint_names, const std::map<int, float>& point_radii, float fallback_point_radius) {
    const auto points = export_geometry(annotation, image_size, keypoint_names);

    std::string output = Meta::toStr(uint16_t(annotation.clid));
    switch(annotation.type) {
        case AnnotationType::EMPTY:
            return {};
        case AnnotationType::BOX:
        case AnnotationType::POSE:
            output += " " + yolo_bbox(annotation_bounds(annotation, points), image_size);
            break;
        case AnnotationType::OBB:
            for(const auto& point : points)
                output += " " + glz::write_json(point.x / image_size.width).value()
                        + " " + glz::write_json(point.y / image_size.height).value();
            return output;
        case AnnotationType::POINT:
            output += " " + glz::write_json(point_radius(annotation.clid, point_radii, fallback_point_radius)).value();
            [[fallthrough]];
        case AnnotationType::SEGMENTATION:
            for(const auto& point : points)
                output += " " + Meta::toStr(point.x / image_size.width) + " " + Meta::toStr(point.y / image_size.height);
            return output;
    }

    if(annotation.type == AnnotationType::POSE) {
        for(size_t i = 0; i < keypoint_names.size(); ++i) {
            // Unlabeled keypoints (invalid placeholders) are emitted with
            // visibility 0 so the slot stays aligned with the schema.
            if(i < annotation.points.size() && annotation.points.at(i).valid()) {
                const auto& point = annotation.points.at(i);
                output += " " + Meta::toStr(point.x() / image_size.width) + " " + Meta::toStr(point.y() / image_size.height) + (point.visible() ? " 2" : " 1");
            } else {
                output += " 0 0 0";
            }
        }
    }

    return output;
}

glz::generic build_coco_json(const cmn::file::PathArray& source, const AnnotationMap& annotations, const std::vector<Frame_t>& image_frames, const Size2& image_size, const std::vector<std::string>& keypoint_names, const std::map<int, float>& point_radii, float fallback_point_radius) {
    std::vector<glz::generic> images;
    std::vector<glz::generic> annotation_json;
    std::map<uint16_t, std::vector<std::string>> category_keypoints;
    const auto counts = count_annotation_types(annotations);
    const bool point_dataset = counts.points > 0 && counts.points + counts.empties == counts.total();
    std::set<uint16_t> point_categories;

    for(const auto& frame : image_frames) {
        images.push_back(glz::generic::object_t{
            {"id", glz::generic(frame.get())},
            {"file_name", glz::generic(frame_stem(source, frame) + ".jpg")},
            {"width", glz::generic(image_size.width)},
            {"height", glz::generic(image_size.height)}
        });
    }

    uint64_t annotation_id = 1;
    for(const auto& [frame, frame_annotations] : annotations) {
        for(const auto& annotation : frame_annotations) {
            const auto points = export_geometry(annotation, image_size, keypoint_names);
            if(annotation.type == AnnotationType::EMPTY)
                continue;
            auto bounds = annotation_bounds(annotation, points);
            glz::generic::object_t object{
                {"id", glz::generic(annotation_id++)},
                {"image_id", glz::generic(frame.get())},
                {"category_id", glz::generic(uint64_t(annotation.clid))},
                {"bbox", glz::generic(bbox_json(bounds))},
                {"area", glz::generic(bounds.width * bounds.height)},
                {"iscrowd", glz::generic(0)}
            };

            if(annotation.type == AnnotationType::SEGMENTATION || annotation.type == AnnotationType::OBB) {
                object["segmentation"] = glz::generic(segmentation_json(points));
                double twice_area = 0;
                for(size_t i = 0; i < points.size(); ++i) {
                    const auto& a = points[i];
                    const auto& b = points[(i + 1) % points.size()];
                    twice_area += double(a.x) * b.y - double(b.x) * a.y;
                }
                object["area"] = std::abs(twice_area) * 0.5;
            } else
                object["segmentation"] = glz::generic(std::vector<glz::generic>{});

            if(annotation.type == AnnotationType::OBB) {
                object["trex_annotation_type"] = std::string("obb");
            } else if(annotation.type == AnnotationType::POINT) {
                point_categories.insert(annotation.clid);
                const auto& point = annotation.points.front();
                object["trex_annotation_type"] = std::string("point");
                object["keypoints"] = glz::generic::array_t{glz::generic(point.x()), glz::generic(point.y()), glz::generic(point.visible() ? 2 : 1)};
                object["num_keypoints"] = 1;
            }

            if(annotation.type == AnnotationType::POSE) {
                std::vector<glz::generic> keypoints;
                keypoints.reserve(keypoint_names.size() * 3);
                uint64_t num_keypoints = 0;
                for(size_t i = 0; i < keypoint_names.size(); ++i) {
                    // COCO visibility: 2 = visible, 1 = hidden, 0 = not labeled.
                    // Invalid placeholders stand in for unlabeled keypoints.
                    if(i < annotation.points.size() && annotation.points.at(i).valid()) {
                        keypoints.emplace_back(annotation.points.at(i).x());
                        keypoints.emplace_back(annotation.points.at(i).y());
                        keypoints.emplace_back(annotation.points.at(i).visible() ? 2 : 1);
                        ++num_keypoints;
                    } else {
                        keypoints.emplace_back(0);
                        keypoints.emplace_back(0);
                        keypoints.emplace_back(0);
                    }
                }
                object["keypoints"] = glz::generic(keypoints);
                object["num_keypoints"] = glz::generic(num_keypoints);
                category_keypoints[annotation.clid] = keypoint_names;
            }

            annotation_json.emplace_back(std::move(object));
        }
    }

    std::vector<glz::generic> categories;

    auto ids = class_ids(annotations);
    std::vector<std::string> names;
    auto map = track::detect::yolo::names::get_map();
    
    for(const auto& [id, name] : map) {
        (void)name;
        ids.insert(id);
    }
    for(auto id : ids) {
        if(map.contains(id)) {
            names.push_back(std::string(map.at(id)));
        } else {
            names.push_back("class_" + Meta::toStr(id));
        }
    }

    for(auto [id, name] : Zip::Zip(ids, names)) {
        glz::generic::object_t category{
            {"id", glz::generic(uint64_t(id))},
            {"name", glz::generic(name)},
            {"supercategory", glz::generic("object")}
        };
        if(auto it = category_keypoints.find(id); it != category_keypoints.end()) {
            std::vector<glz::generic> names;
            for(const auto& name : it->second)
                names.emplace_back(name);
            category["keypoints"] = glz::generic(names);
            category["skeleton"] = glz::generic(std::vector<glz::generic>{});
        } else if(point_dataset || point_categories.contains(id)) {
            category["trex_annotation_type"] = std::string("point");
            category["trex_point_radius"] = point_radius(id, point_radii, fallback_point_radius);
            category["keypoints"] = glz::generic::array_t{glz::generic("point")};
            category["skeleton"] = glz::generic(std::vector<glz::generic>{});
        }
        categories.emplace_back(std::move(category));
    }

    return glz::generic::object_t{
        {"images", glz::generic(images)},
        {"annotations", glz::generic(annotation_json)},
        {"categories", glz::generic(categories)}
    };
}

Summary export_dataset(const Options& options) {
    auto summary = summarize(options);
    if(!summary.can_export())
        throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("Cannot export annotations: ", summary.errors));
    const auto files = file::DataLocation::parse("input", options.source);
    validate_source_paths(files);

    VideoSource source(files);
    source.set_colors(ImageMode::RGB);

    summary = summarize(options, source.length(), source.size());
    if(!summary.can_export()) {
        throw std::invalid_argument(cmn::format<cmn::FormatterType::NONE>("Cannot export annotations: ", summary.errors));
    }

    const auto background_frames = sample_background_frames(options.annotations, source.length(), summary.background_frames, options.background_seed);
    summary.background_frames = background_frames.size();
    summary.total_images = summary.annotated_frames + summary.background_frames;

    ensure_folder(options.output_directory / kSplitDir);

    if(options.format == dataset::format_t::yolo) {
        ensure_folder(options.output_directory / kSplitDir / kImagesDir);
        ensure_folder(options.output_directory / kSplitDir / kLabelsDir);
    }

    const auto annotations = select_annotations(options);
    std::vector<Frame_t> image_frames = annotated_frames(annotations);
    image_frames.insert(image_frames.end(), background_frames.begin(), background_frames.end());
    std::sort(image_frames.begin(), image_frames.end());

    if(options.format == dataset::format_t::yolo) {
        for(const auto& frame : image_frames)
            write_jpeg(source, frame, yolo_image_path(files, options.output_directory, frame), options.jpeg_quality);

        for(const auto& [frame, frame_annotations] : annotations) {
            std::string text;
            for(const auto& annotation : frame_annotations) {
                auto row = annotation_to_yolo(files, annotation, source.size(), options.keypoint_names, options.point_radii, options.fallback_point_radius);
                if(!row.empty())
                    text += row + "\n";
            }
            write_text(yolo_label_path(files, options.output_directory, frame), text);
        }
        for(const auto& frame : background_frames)
            write_text(yolo_label_path(files, options.output_directory, frame), "");

        auto yaml = YamlNode::mapping();
        yaml["train"] = "./train";
        append_yolo_metadata(yaml, annotations, options.keypoint_names, options);
        write_text(options.output_directory / "data.yaml", YamlNode::serialize(yaml));

    } else {
        for(const auto& frame : image_frames)
            write_jpeg(source, frame, coco_image_path(files, options.output_directory, frame), options.jpeg_quality);

        auto json = build_coco_json(files, annotations, image_frames, source.size(), options.keypoint_names, options.point_radii, options.fallback_point_radius);
        auto text = glz::write_json(json).value_or("{}");
        text = glz::prettify_json(text);
        write_text(options.output_directory / kSplitDir / "_annotations.coco.json", text);
    }

    write_text(options.output_directory / "frame_mapping.csv", build_frame_mapping_csv(options, files, image_frames));

    return summary;
}

}
