#include "SettingsPaths.h"
#include <core/TrackingSettings.h>
#include <file/DataLocation.h>
#include <misc/GlobalSettings.h>
#include <pv.h>
#include <video/VideoSource.h>

namespace cmn::settings {

static std::optional<VideoInfo> retrieve_video_info(
     const file::PathArray& source, const pv::File* opened)
{
    try {
        if(is_camera_source(source)) {
            return VideoInfo{
                .base = source,
                .mp4_source = source,
                .resolution = Size2(1920_F, 1080_F), /// TODO: just assuming this for now :(
                .framerate = 24u,
                .finite = false,
                .length = Frame_t{}
            };
            
        } else if(source.has_single_match("pv")) {
            /// we are looking at a .pv file as input
            //if(not quiet)
            //    Print("Should have already loaded this?");
            
            /// if this errors out, we should skip... so we let it through
            std::optional<pv::File> recording;
            const auto& video = opened ? *opened : recording.emplace(source.get_paths().front());
            if(video.size().empty())
                throw InvalidArgumentException("Invalid video size read from ", video.filename());

            std::optional<file::PathArray> resolved;
            try {
                resolved = file::PathArray::from_input(video.header().source.value_or(""));
            } catch(...) {
                /// PASS
            }

            std::optional<file::PathArray> relative;
            if(video.header().metadata) {
                try {
                    Configuration recorded;
                    pv::load_metadata_settings(recorded.values, video.filename(), *video.header().metadata);
                    
                    const auto dir = recorded.value_with_default("output_dir", file::Path{});
                    const auto prefix = recorded.value_with_default("output_prefix", file::RelativePath{});
                    
                    if(not video.header().source) {
                        resolved = recorded.value_with_default("meta_source_path", file::PathArray{});
                    }
                    
                    if(resolved
                       && not resolved->empty_or_invalid())
                    {
                        file::Path recorded_project;
                        
                        if(dir.is_absolute()) {
                            /// we have an `output_dir` so we use that
                            recorded_project = dir / prefix;
                            
                        } else if(dir.empty()
                                  && not prefix.empty()
                                  && not resolved->contains_patterns())
                        {
                            /// if we have no `output_dir` but we have a prefix, this might be an older file
                            /// we expect it to be resolved against the input video `source` fields parent.
                            /// at least as long as thats absolute.
                            /// (which is where the original mp4 file is stored)
                            const auto original = resolved->resolve_if();
                            if(original.has_single_match() && original[0].is_absolute()) {
                                recorded.values["source"] = original;
                                recorded_project = file::DataLocation::parse("output", ".", &recorded);
                            }
                        }
                        
                        if(recorded_project.is_absolute()) {
                            relative = file::lexically_relative(*resolved, recorded_project, default_config::max_relative_levels);
                        }
                    }
                    
                } catch(const std::exception& ex) {
                    FormatWarning("Cannot recover original movie location from ", video.filename(), ": ", ex.what());
                }
            }

            return VideoInfo{
                .base = source,
                .mp4_source = resolved.value_or(file::PathArray{}),
                .resolution = Size2(video.size()),
                .framerate = video.framerate(),
                .finite = true,
                .length = video.length(),
                .relative_to_recorded_project = std::move(relative)
            };
            ///
            
        } else {
            auto video_info = VideoSource::TestVideoSource(source);
            if(not video_info)
                return std::nullopt;
            
            Frame_t length = 0_f;
            short frame_rate{0};
            Size2 resolution;
            for(auto &video : *video_info) {
                length += video.N_frames;
                if(frame_rate == 0) {
                    frame_rate = video.frame_rate;
                    resolution = video.resolution;
                }
            }
            
            //combined.values["meta_video_size"] = Size2(size);
            return VideoInfo{
                .base = source,
                .mp4_source = source,
                .resolution = resolution,
                .framerate = frame_rate,
                .finite = true,
                .length = length
            };
        }
        
    } catch(...) {
        return std::nullopt;
    }
}

std::optional<VideoInfo> retrieve_video_info(const file::PathArray& source) {
    return retrieve_video_info(source, nullptr);
}

std::optional<std::string> video_source_error(const file::PathArray& source) {
    if(source.empty_or_invalid() || is_camera_source(source))
        return std::nullopt;
    if(source.needs_resolving())
        return video_source_error(source.resolved_at());
    if(source.any_files_are("pv") && not source.all_files_are("pv"))
        return "The source mixes PV recordings with raw input files. Select PV recordings or raw inputs separately.";
    if(source.all_files_are("pv") && not source.has_single_match())
        return format<FormatterType::NONE>("Tracking requires one PV recording. Selected ", source, ".");
    return std::nullopt;
}

file::Filename choose_output_name() {
    return GlobalSettings::read([](const Configuration& config) {
        return settings::choose_output_name(config);
    });
}

/// Derives the default recording name using the effective input location.
static file::Filename choose_output_name(const file::PathArray& source, const Configuration* map) {
    if(source.empty_or_invalid())
        return {};
    if(is_camera_source(source))
        return file::Filename(file::Path(*source.expression()).add_extension("pv"));

    const auto files = file::DataLocation::parse("input", source, map);
    if(files.has_single_match("pv"))
        return file::Filename(files[0].filename());

    const file::Path name(file::find_basename(files));
    return name.empty() ? file::Filename{} : file::Filename(name.add_extension("pv"));
}

file::Filename choose_output_name(const file::PathArray& source) {
    return choose_output_name(source, nullptr);
}

/// Uses an explicit filename first, then the caller's matches or the configured source.
static file::Filename choose_output_name(const Configuration& map, const file::PathArray* matches) {
    const auto requested = map.value_with_default("filename", file::Filename{});
    if(not requested.path().empty())
        return file::Filename(requested.path().add_extension("pv"));

    if(matches)
        return choose_output_name(*matches, &map);
    return choose_output_name(map.value_with_default("source", file::PathArray{}), &map);
}

file::Filename choose_output_name(const Configuration& map) {
    return choose_output_name(map, nullptr);
}

file::Path resolve_recording_path() {
    return GlobalSettings::read([](const Configuration& config) {
        return resolve_recording_path(config);
    });
}

file::Path resolve_recording_path(const Configuration& map) {
    const auto source = map.at("source").value<file::PathArray>();
    return resolve_recording_path(map, source);
}

file::Path resolve_recording_path(const Configuration& map, const file::PathArray& source) {
    const bool camera = is_camera_source(source);
    if(not camera && source.needs_resolving())
        return resolve_recording_path(map, source.resolved_at());
    if(source.empty_or_invalid() || video_source_error(source))
        return {};

    // One PV match identifies the recording to open. A raw source uses the
    // configured conversion output. Source validation rejects multiple PVs
    // and selections that mix PVs with raw files.
    if(not camera && source.has_single_match("pv"))
        return file::DataLocation::parse("input", source[0], &map);
    const auto name = choose_output_name(map, &source);
    return file::DataLocation::parse("output", name.path(), &map);
}

Float2_t infer_cm_per_pixel(const Configuration* map) {
    using Type = track::Settings::cm_per_pixel_t;
    static constexpr std::string_view key = "cm_per_pixel";

    std::optional<Type> cm_per_pixel;
    if(not map) {
        cm_per_pixel = GlobalSettings::read_value<Type>(key);
    } else if(auto v = map->at(key); v.valid()) {
        cm_per_pixel = v.value<Type>();
    }

    if(not cm_per_pixel || *cm_per_pixel == 0_F) {
        return 1_F;
    }

    return *cm_per_pixel;
}

Float2_t infer_meta_real_width_from(const pv::File& file, const Configuration* map) {
    using Type = Float2_t;
    static constexpr std::string_view key = "meta_real_width";

    std::optional<Type> meta_real_width;
    if(not map) {
        meta_real_width = GlobalSettings::read_value<Type>(key);
    } else if(auto v = map->at(key); v.valid()) {
        meta_real_width = v.value<Type>();
    }

    if(not meta_real_width || *meta_real_width == 0_F) {
        if(file.header().meta_real_width <= 0) {
            if(not READ_SETTING_WITH_DEFAULT(quiet, false))
                FormatWarning(
                    "This video does not set `",
                    no_quotes(key),
                    "`. Please set this value during conversion (see https://trex.run/docs/parameters_trex.html#meta_real_width for details). Defaulting to 30cm."
                );
            return 30_F;
        }
        return file.header().meta_real_width;
    }

    return *meta_real_width;
}

/// tries to find the current video source based on the provided settings
/// this is what should go into `meta_source_path`
std::expected<file::PathArray, std::string> resolve_video_source(const Configuration& values, const pv::File* video) {
    if(video) {
        const auto pv = file::DataLocation::parse("input", video->filename().add_extension("pv"), &values);
        return resolve_video_source(values, retrieve_video_info(file::PathArray::from_file(pv), video));
    }

    auto source = values.value_with_default("source", file::PathArray{});

    const bool camera = is_camera_source(source);
    if(not camera)
        source = file::DataLocation::parse("input", source, &values);
    else
        return source;

    /// validate source in general (not mixing pvs and videos, etc)
    if(auto error = video_source_error(source))
        return std::unexpected(*error);

    std::optional<VideoInfo> info = retrieve_video_info(source);
    return resolve_video_source(values, info);
}

std::expected<file::PathArray, std::string> resolve_video_source(const Configuration& values, const std::optional<VideoInfo>& info) {
    
    const auto requested = values.value_with_default("source", file::PathArray{});
    if(not requested.empty_or_invalid()
       && not is_camera_source(requested))
    {
        const auto selected = file::DataLocation::parse("input", requested, &values);
        if(auto error = video_source_error(selected))
            return std::unexpected(*error);

        const bool pv = info
            && not info->base.needs_resolving()
            && info->base.has_single_match("pv");
        
        const bool recording_shorthand = pv && not requested.contains_patterns()
            && selected.has_single_match() && not selected[0].has_extension();
        if(not selected.has_single_match("pv") && not recording_shorthand) {
            // A cached video probe can outlive a file that has moved.
            if(   not selected.empty()
               && std::ranges::all_of(selected, [](const auto& path) { return path.is_regular(); })
               && ((info && info->base == selected) || retrieve_video_info(selected)))
            {
                return selected;
            }
            return std::unexpected(format<FormatterType::NONE>("Cannot open the selected video input ", requested, "."));
        }
    }
    
    auto meta_source_path = values.value_with_default("meta_source_path", file::PathArray{});
    if(meta_source_path.empty_or_invalid() && info)
        meta_source_path = info->mp4_source;
    if(is_camera_source(meta_source_path))
        return meta_source_path;
    
    return resolve_next_to_source(meta_source_path, values, info, [](const file::PathArray& input) -> bool {
        // The video probe can return cached information for files that have moved.
        if(   input.any_files_are("pv")
           || not std::ranges::all_of(input, [](const auto& path) { return path.is_regular(); }))
        {
            return false;
        }
        auto video_test = VideoSource::TestVideoSource(input);
        if(not video_test) {
            return false;
        }
        
        try {
            VideoSource video(input);
            return true;

        } catch (...) {
            return false;
        }
    });
}

std::expected<file::PathArray, std::string> resolve_precomputed_csv(const file::PathArray& precomputed_csv, const Configuration& values, const std::optional<VideoInfo>& info)
{
    return resolve_next_to_source(precomputed_csv, values, info, [](auto& result) {
        if( not std::ranges::all_of(result.resolve_if(), [](const auto& path) { return path.is_regular() && path.has_extension("csv"); }) ) {
            return false;
        }
        for(auto &p : result) {
            
        }
        return true;
    });
}

std::expected<file::PathArray, std::string> resolve_next_to_source(const file::PathArray& meta_source_path, const Configuration& values, const std::optional<VideoInfo>& info, const std::function<bool(const file::PathArray&)>& is_valid) {
    const bool pv = info
        && not info->base.needs_resolving()
        && info->base.has_single_match("pv");
    
    std::vector<file::PathArray> tests;
    const auto add_candidate = [&](const char* purpose, const file::PathArray& paths, const Configuration& map) {
        auto candidate = file::DataLocation::parse(purpose, paths, &map);
        if(not candidate.empty() && not contains(tests, candidate))
            tests.push_back(std::move(candidate));
    };
    
    if(not meta_source_path.empty_or_invalid()) {
        auto resolved = meta_source_path.resolve_if();
        if(std::ranges::all_of(resolved, [](const auto& path) { return path.is_absolute() && path.is_regular(); }))
        {
            add_candidate("output", resolved, values);
        }
    }
    
    Configuration recorded_project;
    /// 0. if there is a single pv file we are opening as source
    /// and the `meta_source_path` is relative, check relative to source first.
    if(pv) {
        /// set output directory to the pvs parent dir
        recorded_project.values["output_dir"] = info->base[0].remove_filename();
        if(not meta_source_path.empty_or_invalid())
            add_candidate("output", meta_source_path, recorded_project);
    }
    
    if(not meta_source_path.empty_or_invalid()) {
        auto resolved = file::DataLocation::parse("output", meta_source_path, &values);//meta_source_path.resolve_if();
        if(std::ranges::all_of(resolved, [](const auto& path) { return path.is_absolute() && path.is_regular(); }))
        {
            add_candidate("output", resolved, values);
        }
    }
    
    const auto requested_source = values.value_with_default("source", file::PathArray{});
    if(not requested_source.empty_or_invalid()
       && not is_camera_source(requested_source)
       && not pv)
    {
        const auto selected = file::DataLocation::parse("input", requested_source, &values);
        if(   not selected.empty()
           && std::ranges::all_of(selected, [](const auto& path) { return path.is_regular(); })
           && ((info && info->base == selected) || retrieve_video_info(selected)))
        {
            if(auto parent = file::find_parent(selected)) {
                auto r = meta_source_path.resolve_if(*parent);
                recorded_project.values["output_dir"] = *parent;
                
                auto resolved = file::DataLocation::parse("output", r, &recorded_project);
                if(auto result = resolved.filenames(*parent)) {
                    auto &[base, filenames] = *result;
                    
                    Configuration recorded_project;
                    if(not base.empty()
                       && not base.is_absolute())
                    {
                        recorded_project.values["output_dir"] = *parent / base;
                    } else {
                        recorded_project.values["output_dir"] = *parent;
                    }
                    
                    /// can resolve to relative filenames
                    add_candidate("output", filenames, recorded_project);
                }
            }
        }
    }
    

    /// 1. try the configured path relative to output_dir/output_prefix.
    /// if the path is absolute then both locations give the same candidate.
    if(not meta_source_path.empty_or_invalid()) {
        add_candidate("output", meta_source_path, values);
    }

    /// 2. given a single pv file as source, if we cant find the mp4 using "output"
    /// try the original stored in the header. a relative header path starts in
    /// the directory we are opening the pv from. if the project moved, its
    /// recorded layout can also locate a movie originally saved as an absolute path.
    if(   pv
       && not info->mp4_source.empty_or_invalid()
       && not is_camera_source(info->mp4_source))
    {
        if(info->mp4_source != meta_source_path)
            add_candidate("output", info->mp4_source, recorded_project);

        if(info->relative_to_recorded_project)
            add_candidate("output", *info->relative_to_recorded_project, recorded_project);
    }

    /// 3. Older original-video settings can still be relative to the launch directory.
    /// this shouldn't happen that often, but it could just be that in our launch directory
    /// we already have the files we're looking for, so open them there as a last resort.
    if(not meta_source_path.empty_or_invalid()) {
        add_candidate("input", meta_source_path, values);
    }

    /// 4. try the local filename beside the pv, then inside whatever resolves
    /// to the "output" directory with our current settings.
    const auto expression = meta_source_path.expression();
    if(   not meta_source_path.empty_or_invalid()
       && not meta_source_path.contains_patterns()
       && (expression || meta_source_path.has_single_match()))
    {
        const file::Path path = expression ? file::Path(*expression) : meta_source_path[0];
        // A recording may have moved together with its original movie.
        const auto local = file::PathArray::from_file(path.filename());
        if(pv)
            add_candidate("output", local, recorded_project);

        add_candidate("output", local, values);
    }

    auto success = [&] -> std::optional<file::PathArray> {
        for(const auto& input : tests) {
            if(is_valid(input))
                return input;
        }
        return std::nullopt;
    }();
    
    if(success)
        return *success;
    return std::unexpected("Was unable to find "+meta_source_path.toStr()+", tried "+ Meta::toStr(tests));
}

}
