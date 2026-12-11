#include "DrawAnnotationExportOptions.h"
#include <misc/Path.h>
#include <tracking/AnnotationExporter.h>
#include <core/DetectionTypes.h>
#include <core/SettingsPaths.h>
#include <file/DataLocation.h>
#include <gui/DrawStructure.h>
#include <gui/DynamicGUI.h>
#include <gui/dyn/Action.h>
#include <gui/types/Layout.h>
#include <gui/ParseLayoutTypes.h>
#include <misc/GlobalSettings.h>
#include <misc/default_settings.h>
#include <ui/Scene.h>
#include <ui/WorkProgress.h>
#include <portable-file-dialogs.h>

namespace cmn::gui {
namespace {

using namespace dyn;
using namespace track;
using namespace track::detect;
using namespace track::detect::annotation_export;
namespace dataset = track::detect::annotation_dataset;

std::string join(const std::vector<std::string>& parts, const std::string& separator) {
    std::string out;
    for(const auto& part : parts) {
        if(!out.empty())
            out += separator;
        out += part;
    }
    return out;
}

}

struct DrawAnnotationExportOptions::Data {
    PlaceinLayout _layout;
    Entangled parent;
    DynamicGUI _gui;

    Format _format{dataset::format_t::yolo};
    std::optional<pfd::select_folder> _folder_dialog;

    Summary _summary;
    glz::generic _info;
    
    std::shared_ptr<pv::File> _video;
    std::shared_ptr<Tracker> _tracker;

    Data(std::shared_ptr<pv::File>&& video, std::shared_ptr<Tracker>&& tracker)
        : parent(Box(120, 90, 0, 0)), _video(std::move(video)), _tracker(std::move(tracker))
    {
        parent.set_draggable();
        parent.update([&](Entangled& e) {
            e.advance_wrap(_layout);
        });
    }

    ~Data() {
        if(_folder_dialog)
            _folder_dialog->kill();
    }

    std::map<size_t, std::string> configured_keypoint_names() const {
        auto configured = READ_SETTING(detect_keypoint_names, track::detect::KeypointNames);
        if(configured.names)
            return *configured.names;
        return {};
    }

    AnnotationMap annotations() const {
        auto map = READ_SETTING_WITH_DEFAULT(track_detect_annotations, AnnotationMap{});
        if(!map)
            map.init();
        return map;
    }

    file::Path output_directory() const {
        const auto annotation_export_output_path = READ_SETTING_WITH_DEFAULT(annotation_export_output_path, std::optional<file::Path>{});
        if(annotation_export_output_path
           && not annotation_export_output_path->empty())
        {
            return annotation_export_output_path->is_absolute()
                ? *annotation_export_output_path
                : file::DataLocation::parse("output", *annotation_export_output_path);
        }

        file::Path input = READ_SETTING(filename, file::Filename).path();
        if(input.empty()) {
            auto source = READ_SETTING(source, file::PathArray);
            input = file::Path(file::find_basename(source)).filename();
        }
        if(input.has_extension("pv"))
            input = input.remove_extension();
        if(input.empty())
            input = file::Path("annotation_dataset");

        std::string folder = (std::string)input.filename() + "_annotations_" + _format.str();
        return file::DataLocation::parse("output", folder);
    }

    Options make_options(const AnnotationMap& map) const {
        Options options;
        options.format = _format;
        options.detect_format = READ_SETTING(detect_format, ObjectDetectionFormat_t);
        options.annotations = map;
        options.point_radii = READ_SETTING(detect_point_radii, std::map<int, float>);
        const auto image_size = READ_SETTING(individual_image_size, Size2);
        options.fallback_point_radius = 0.5f * std::max(image_size.width, image_size.height);
        options.output_directory = output_directory();
        auto range = READ_SETTING(video_conversion_range, Range<long_t>);
        if(range.start >= 0)
            options.source_start = Frame_t(range.start);
        options.keypoint_names = default_keypoint_names(select_annotations(options), configured_keypoint_names());
        return options;
    }

    std::string summary_text() const {
        std::vector<std::string> parts;
        if(_summary.counts.boxes > 0)
            parts.push_back(Meta::toStr(_summary.counts.boxes) + " boxes");
        if(_summary.counts.segmentations > 0)
            parts.push_back(Meta::toStr(_summary.counts.segmentations) + " segmentations");
        if(_summary.counts.poses > 0)
            parts.push_back(Meta::toStr(_summary.counts.poses) + " poses");
        if(_summary.counts.obbs > 0)
            parts.push_back(Meta::toStr(_summary.counts.obbs) + " OBBs");
        if(_summary.counts.points > 0)
            parts.push_back(Meta::toStr(_summary.counts.points) + " points");
        if(_summary.counts.empties > 0)
            parts.push_back(Meta::toStr(_summary.counts.empties) + " empty frames");

        std::string text = "Exporting <b>" + Meta::toStr(_summary.counts.total()) + "</b> annotations";
        if(!parts.empty())
            text += " (" + join(parts, ", ") + ")";
        text += " in <b>" + Meta::toStr(_summary.annotated_frames) + "</b> images.";

        if(_summary.counts.poses > 0)
            text += "\nPose keypoints: <nr>" + Meta::toStr(_summary.keypoint_names.size()) + "</nr> (" + join(_summary.keypoint_names, ", ") + ")";

        text += "\nOutput: <c><cyan>" + _summary.output_directory.str() + "</cyan></c>";

        if(!_summary.errors.empty())
            text += "\n<red>" + settings::htmlify(_summary.errors.front()) + "</red>";
        else if(!_summary.warnings.empty())
            text += "\n<yellow>" + settings::htmlify(_summary.warnings.front()) + "</yellow>";
        return text;
    }

    void update_info() {
        auto map = annotations();
        auto raw_counts = count_annotation_types(map);
        auto options = make_options(map);

        std::optional<Frame_t> source_length;
        if(auto length = READ_SETTING(video_length, uint64_t); length > 0)
            source_length = Frame_t(narrow_cast<Frame_t::number_t>(length));

        std::optional<Size2> source_size;
        if(auto size = READ_SETTING(video_size, Size2); size.width > 0 && size.height > 0)
            source_size = size;

        _summary = summarize(options, source_length, source_size);

        _info = glz::generic::object_t{
            {"format", glz::generic(_format.str())},
            {"has_output_directory", glz::generic(READ_SETTING(annotation_export_output_path, std::optional<file::Path>).has_value())},
            {"default_output_directory", glz::generic(utils::find_replace(options.output_directory.str(), {{"<", "&lt;"}, {">", "&gt;"}}))},
            {"detect_format", glz::generic(options.detect_format.str())},
            {"selected_count", glz::generic(_summary.counts.total())},
            {"has_annotations", glz::generic(raw_counts.total() > 0)},
            {"can_export", glz::generic(_summary.can_export())},
            {"summary", glz::generic(summary_text())}
        };
    }

    void init_gui() {
        if(_gui)
            return;

        _gui = DynamicGUI{
            .gui = SceneManager::getInstance().gui_task_queue(),
            .path = "annotation_export_layout.json",
            .context = [&]() {
                dyn::Context context;
                context.actions = {
                    ActionFunc("set-format", [this](const Action& action) {
                        REQUIRE_EXACTLY(1, action);
                        _format = Meta::fromStr<Format>(action.first());
                    }),
                    ActionFunc("initialize-output-directory", [this](const Action&) {
                        SETTING(annotation_export_output_path) = std::optional<file::Path>{output_directory()};
                    }),
                    ActionFunc("choose-output-directory", [this](const Action&) {
                        if(_folder_dialog)
                            return;
                        auto folder = output_directory();
                        if(!folder.is_folder())
                            folder = folder.remove_filename();
                        if(!folder.is_folder())
                            folder = {};
                        _folder_dialog.emplace("Select output folder", folder.str());
                    }),
                    ActionFunc("close", [](const Action&) {
                        SETTING(gui_show_annotation_export_options) = false;
                    }),
                    ActionFunc("choose-file", [](const Action& action) {
                        REQUIRE_AT_LEAST(1, action);
                        WorkProgress::add_queue("Selecting file", [action]() {
                            auto parm = action.parameters.front();
                            auto folder = action.parameters.size() > 1 ? action.parameters.at(1) : std::string{};
                            if(parm == "meta_source_path") {
                                const auto source = READ_SETTING(meta_source_path, file::PathArray);
                                if(not settings::is_camera_source(source)) {
                                    const auto resolved = file::DataLocation::parse("output", source);
                                    folder = file::find_parent(resolved).value_or(file::Path{}).str();
                                }
                            }
                            if(not file::Path{folder}.is_folder())
                                folder = {};

                            std::vector<std::string> filters;
                            if(action.parameters.size() > 2)
                                filters.insert(filters.end(), action.parameters.begin() + 2, action.parameters.end());

                            const auto flags = parm == "meta_source_path" ? pfd::opt::multiselect : pfd::opt::none;
                            pfd::open_file dialog("Select a file", folder, filters, flags);
                            auto files = WorkProgress::wait_for_file_dialog(dialog);
                            if(!files.empty())
                                GlobalSettings::write([&](Configuration& config) {
                                    if(parm == "meta_source_path")
                                        config.values[parm] = file::PathArray::from_files(std::vector<file::Path>(files.begin(), files.end()));
                                    else
                                        config.values[parm].get().set_value_from_string(files.front());
                                });
                        });
                    }),
                    ActionFunc("export", [this](const Action&) {
                        auto options = make_options(annotations());
                        auto values = GlobalSettings::read([](const Configuration& config) { return config; });

                        WorkProgress::add_queue("Exporting annotations...", [options = std::move(options), values = std::move(values), video = _video]() mutable {
                            auto show_error = [](std::string message) {
                                SETTING(gui_show_annotation_export_options) = true;

                                SceneManager::enqueue([message = std::move(message)](IMGUIBase*, DrawStructure& graph) {
                                    graph.dialog(
                                        "Annotation export failed.\n\n" + settings::htmlify(message),
                                        "Export Error",
                                        "Okay"
                                    );
                                });
                            };

                            try {
                                const auto original = settings::resolve_video_source(values, video.get());
                                const auto requested = values.at("meta_source_path").value<file::PathArray>();
                                if(not original && not requested.empty_or_invalid() && not settings::is_camera_source(requested))
                                    throw std::runtime_error(original.error());
                                options.source = original && not settings::is_camera_source(*original)
                                    ? *original : values.at("source").value<file::PathArray>();
                                auto summary = export_dataset(options);
                                Print("Exported annotation dataset to ", summary.output_directory, ".");
                                SETTING(gui_show_annotation_export_options) = false;
                            } catch(const std::exception& e) {
                                show_error(e.what());
                            } catch(...) {
                                show_error("Unknown annotation export error.");
                            }
                        });
                    }),
                    ActionFunc("export-behavior", [this](const Action&) {
                        auto options = make_options(annotations());

                        WorkProgress::add_queue("Exporting behavior annotations...", [this, options]() {
                            auto show_error = [](std::string message) {
                                SETTING(gui_show_annotation_export_options) = true;

                                SceneManager::enqueue([message = std::move(message)](IMGUIBase*, DrawStructure& graph) {
                                    graph.dialog(
                                        "Export failed.\n\n" + settings::htmlify(message),
                                        "Export Error",
                                        "Okay"
                                    );
                                });
                            };

                            try {
                                track::annotation_export::export_tag_annotations(
                                    track::annotation_export::TagDatasetConfig{
                                        .tracker = _tracker,
                                        .video_file = _video
                                    });
                                //Print("Exported annotation dataset to ", summary.output_directory, ".");
                                SETTING(gui_show_annotation_export_options) = false;
                            } catch(const std::exception& e) {
                                show_error(e.what());
                            } catch(...) {
                                show_error("Unknown annotation export error.");
                            }
                        });
                    })
                };

                context.variables = {
                    VarFunc("info", [this](const VarProps&) -> const glz::generic& {
                        return _info;
                    })
                };
                return context;
            }(),
            .base = nullptr
        };
    }

    void draw(DrawStructure& graph) {
        init_gui();
        if(_folder_dialog && _folder_dialog->ready(0)) {
            auto folder = _folder_dialog->result();
            if(!folder.empty())
                SETTING(annotation_export_output_path) = std::optional<file::Path>{file::Path(folder)};
            _folder_dialog.reset();
        }
        update_info();

        parent.set(ZIndex{10});
        graph.wrap_object(parent);
        //parent.set_scale(graph.scale().reciprocal());
        _gui.update(graph, &_layout);
        parent.auto_size(Margin{10, 10});
    }
};

DrawAnnotationExportOptions::DrawAnnotationExportOptions(std::shared_ptr<pv::File> video, std::shared_ptr<Tracker> tracker)
    : _data(new Data(std::move(video), std::move(tracker)))
{
}

DrawAnnotationExportOptions::~DrawAnnotationExportOptions() {
    delete _data;
}

void DrawAnnotationExportOptions::draw(DrawStructure& graph) {
    _data->draw(graph);
}

}
