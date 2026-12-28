#include "ConvertScene.h"
#include <python/Detection.h>
#include <core/indicators.h>
#include <core/TaskPipeline.h>
#include <core/tomp4.h>
#include <gui/GuiTypes.h>
#include <misc/Image.h>
#include <gui/IMGUIBase.h>
#include <video/VideoSource.h>
#include <file/DataLocation.h>
#include <misc/Path.h>
#include <grabber/misc/Camera.h>
#include <grabber/misc/Webcam.h>
#include <core/default_config.h>
#include <tracking/IndividualManager.h>
#include <misc/ThreadManager.h>
#include <ui/RecentItems.h>
#include <file/PathArray.h>
#include <ui/Coordinates.h>
#include <ui/Label.h>
#include <gui/ParseLayoutTypes.h>
#include <misc/CommandLine.h>
#include <gui/dyn/Action.h>
#include <gui/dyn/ParseText.h>
#include <core/TerminalProgress.h>
#include <core/TileBuffers.h>
#include <core/DetectionTypes.h>
#include <python/OverlayedVideo.h>
#include <tracking/Individual.h>
#include <tracking/Stuffs.h>
#include <tracking/TrackletInformation.h>
#include <tracking/LockGuard.h>
#include <ui/Segmenter.h>
#include <ui/ScreenRecorder.h>
#include <gui/DynamicGUI.h>
#include <python/PythonWrapper.h>
#include <ui/WorkProgress.h>
#include <misc/CTCollection.h>
#include <misc/ObjectCache.h>
#include <ui/GuiSettings.h>
#include <ui/PreviewAdapterElement.h>
#include <tracking/FilterCache.h>
#include <ui/LabelWrapper.h>
#include <ui/LabelElement.h>
#include <ui/Skelett.h>
#include <ui/Bowl.h>
#include <ml/ClosedLoop.h>
#include <core/SettingsPaths.h>
#include <ui/GuiSettings.h>
#include <tracking/Tracker.h>

namespace cmn::gui {
namespace ind = indicators;
using namespace dyn;
using Skeleton = blob::Pose::Skeleton;

read_once<bool> ConvertScene::force_start_over;

template<typename T>
    requires has_to_json_method<std::remove_cvref_t<T>>
glz::generic to_json(T&& obj) {
    if constexpr (_clean_same<Vec2, T>) {
        glz::generic p;
        p["x"] = obj.x;
        p["y"] = obj.y;
        return p;
    } else if constexpr (_clean_same<Size2, T>) {
        glz::generic p;
        p["x"] = obj.width;
        p["y"] = obj.height;
        return p;
    } else if constexpr(_clean_same<Bounds, T>) {
        glz::generic p;
        p["x"] = obj.x;
        p["y"] = obj.y;
        p["w"] = obj.width;
        p["h"] = obj.height;
        return p;
    } else if constexpr(_clean_same<cmn::blob::Pose, T>) {
        std::vector<glz::generic> j;
        for(size_t i = 0; i < obj.points.size(); ++i) {
            glz::generic p;
            p["x"] = obj.points[i].x;
            p["y"] = obj.points[i].y;
            j.push_back(p);
        }
        return j;
    } else
        return obj.to_json();
}

uint64_t interleaveBits(const Vec2& pos) {
    uint32_t x(pos.x), y(pos.y);
    uint64_t z = 0;
    for (uint64_t i = 0; i < sizeof(uint32_t) * 8; ++i) {
        z |= (x & (1ULL << i)) << i | (y & (1ULL << i)) << (i + 1);
    }
    return z;
}

struct ConvertScene::Data {
    Segmenter* _segmenter{nullptr};
    LabelCache_t _unassigned_labels;

    // External images for background and overlay
    std::shared_ptr<ExternalImage> _background_image = std::make_shared<ExternalImage>(),
                                   _overlay_image = std::make_shared<ExternalImage>();

    // Vectors for object blobs and GUI objects
    std::vector<pv::BlobPtr> _object_blobs, _tmp_store_blobs;
    SegmentationData _current_data;
    SegmentationData _tmp_store_data;
    PPFrame _tmp_store_frame, _current_frame;
    
    std::map<Idx_t, std::shared_ptr<constraints::FilterCache>> filter_cache;
    std::map<Idx_t, BdxAndPred> fish_selected_blobs;
    
    cmn::CallbackFuture callback;
    std::optional<blob::Pose::Skeletons> skelet;
    
    std::mutex _current_json_mutex;
    glz::generic _current_json;

    // Individual properties for each object
    glz::generic _primary_selection;
    std::vector<Vec2> _zoom_targets;
    std::vector<std::shared_ptr<VarBase_t>> _untracked_gui, _tracked_gui;
    std::map<Idx_t, glz::generic> _individual_properties;
    std::vector<glz::generic> _untracked_properties;
    std::vector<glz::generic*> _tracked_properties;
    std::unordered_map<pv::bid, Identity> _visible_bdx;
    std::vector<std::vector<Vertex>> _trajectories;
    std::vector<std::tuple<Color, std::vector<Vec2>>> _postures;
    
    std::vector<Idx_t> _inactive_ids;
    std::vector<Idx_t> _active_ids;

    std::unordered_map<Idx_t, Label_t> _labels;
    std::vector<std::unique_ptr<Skelett>> _skeletts;
    std::unordered_map<Idx_t, std::tuple<Frame_t, Bounds>> _last_bounds;
    
    ScreenRecorder _recorder;
    
    cmn::terminal::progress::ProgressBar bar = cmn::terminal::progress::make_progress_bar({
        .width = 50,
        .postfix = "Converting video..."
    });

    ind::ProgressSpinner spinner{
        ind::option::PostfixText{""},
        ind::option::ForegroundColor{ind::Color::white},
        ind::option::SpinnerStates{cmn::terminal::progress::spinner_states()},
        ind::option::FontStyles{std::vector<ind::FontStyle>{ind::FontStyle::bold}}
    };
    
    double dt = 0;
    size_t bar_spinner_index = 0;
    std::atomic<double> _time{0};
    std::unique_ptr<Bowl> _bowl;
    
    std::optional<ml::ClosedLoop> _closed_loop;
    
    Size2 output_size;
    Size2 video_size;
    Vec2 _last_mouse;
    
    // Frame data
    std::atomic<Frame_t> _actual_frame;
    std::atomic<Frame_t> _video_frame;
    
    dyn::DynamicGUI dynGUI;
    std::future<std::optional<std::set<std::string_view>>> _retrieve_video_info;
    std::set<std::string_view> _recovered_error;
    
    Frame_t last_frame;
    Timer timer;
    
    Data() {
        reset_properties();
    }
    
    void reset_properties() {
        _primary_selection["color"] = to_json(Transparent);
        _primary_selection["bdx"] = to_json(pv::bid());
        _primary_selection["fdx"] = to_json(Idx_t());
        _primary_selection["visible"] = false;
        _primary_selection["tracked"] = false;
        _primary_selection["speed"] = 0.f;
        _primary_selection["has_neighbor"] = false;
        _primary_selection["p"] = 0.0f;
        _primary_selection["pos"] = to_json(Vec2());
        _primary_selection["ps"] = cvt2json(std::vector<std::tuple<double, double, double>>{});
        
        for (auto& [id, map] : _individual_properties) {
            map["visible"] = false;
        }
    }
    
    void drawBlobs(DrawStructure&, Frame_t, const std::map<uint16_t, std::string_view>& detect_classes, const Vec2& scale, Vec2 offset, const std::unordered_map<pv::bid, Identity>& visible_bdx, bool dirty);
    // Helper function to draw outlines
    void drawOutlines(DrawStructure& graph, const Size2& scale, Vec2 offset);
    void paint_blob_prediction(DrawStructure& graph, const Color& tracked_color, const pv::Blob& blob) {
        if(blob.prediction().valid()
           && blob.prediction().outlines.has_holes())
        {
            for(auto &line : blob.prediction().outlines.lines) {
                std::vector<Vec2> v = line;
                graph.line(gui::Line::Points_t{ v }, gui::LineClr{ tracked_color.alpha(150) });
            }
        }
    }
    void check_video_info(bool wait, std::set<std::string_view>*);
    void retry_video_info();
    
    bool fetch_new_data();
    void update_background_image();
    
    dyn::DynamicGUI init_gui(Base* window);
    void check_gui(DrawStructure& graph, Base* window) {
        if(not dynGUI && _segmenter) {
            dynGUI = init_gui(window);
            
            dynGUI.context.custom_elements["preview"] = std::unique_ptr<CustomElement>(new PreviewAdapterElement([this]() -> std::shared_ptr<const track::Tracker>
            {
                return _segmenter ? _segmenter->tracker() : nullptr;
            }, [this]() -> const track::PPFrame*
            {
                return &_current_frame;
                
            }, [this](Idx_t fdx) -> std::tuple<const constraints::FilterCache*, std::optional<BdxAndPred>>
            {
                const constraints::FilterCache* filters{nullptr};
                if(auto it = filter_cache.find(fdx);
                   it != filter_cache.end())
                {
                    filters = it->second.get();
                }
                
                if(auto it = fish_selected_blobs.find(fdx);
                   it != fish_selected_blobs.end())
                {
                    return {filters, it->second.clone()};
                }
                
                return {filters, std::nullopt};
            }));
            dynGUI.context.custom_elements["label"] = std::unique_ptr<CustomElement>(
                     new LabelElement(&_unassigned_labels, &_labels, [this]() -> double
                     {
                         return dt;
                     })
            );
        }
        
        dynGUI.update(graph, nullptr);
    }
    void draw(bool dirty, DrawStructure& graph, Base* window);
    bool retrieve_and_prepare_data();
    void draw_scene(DrawStructure& graph, const detect::yolo::names::map_t& detect_classes, bool dirty);
    
    glz::generic frame_info() {
        std::unique_lock guard{_current_json_mutex};
        return _current_json;
    }
};

Segmenter& ConvertScene::segmenter() const {
    if(not _data || not _data->_segmenter)
        throw U_EXCEPTION("No segmenter exists.");
    return *_data->_segmenter;
}

glz::generic ConvertScene::fish = []() {
    glz::generic fish;
    fish["name"] = std::string("fish0");
    fish["color"] = to_json(Red);
    fish["pos"] = to_json(Vec2(100, 150));
    return fish;
}();

IMPLEMENT(ConvertScene::_video_info);

//Size2 ConvertScene::output_size() const {
//    return segmenter().output_size();
//}

ConvertScene::ConvertScene(Base& window, std::function<void(ConvertScene&)> on_activate, std::function<void(ConvertScene&)> on_deactivate) : Scene(window, "convert-scene",
    [this](Scene&, DrawStructure& graph) {
        _draw(graph);
    }),
/*menu{
    ,
    [this](const std::string& name) {
        if (name == "gui_frame") {
            this->segmenter().reset(READ_SETTING(gui_frame, Frame_t));
        }
    }
},*/
_on_activate(on_activate),
_on_deactivate(on_deactivate)

{ }

ConvertScene::~ConvertScene() {
    if (_data && _data->_segmenter) {
        try {
            deactivate();
        } catch(const std::exception& ex) {
            SceneManager::getInstance().back_to_default_after(SceneManager::AlwaysAsync{}, ex.what());
        }
    }
}

void ConvertScene::set_segmenter(Segmenter* seg) {
    if(not _data)
        _data = std::make_unique<Data>();
    
    assert(_data->_segmenter == nullptr);
    _data->_segmenter = seg;
    update_progress_callback();
}

void ConvertScene::update_progress_callback() {
    if(not _data
       || not _data->_segmenter)
    {
        return;
    }
    
    _data->_segmenter->set_progress_callback([this](float percent){
        if(std::isnan(percent)
           || std::isinf(percent))
        {
            _data->spinner.tick();
            static std::once_flag flag;
            std::call_once(flag, [](){
                FormatWarning("Percent is infinity.");
            });
            return;
        }
        
        if(percent >= 0) {
            float fps;
            {
                fps = AbstractBaseVideoSource::_fps.load();
                auto samples = AbstractBaseVideoSource::_samples.load();
                fps = samples > 0 ? fps / samples : 0;
            }
            
            cmn::terminal::progress::advance_progress_bar_spinner(_data->bar, _data->bar_spinner_index);
            _data->bar.set_progress(percent);
            if(fps > 0) {
                auto video_length = Meta::toStr(_video_length.load());
                
                _data->bar.set_postfix("Converting "+Meta::toStr(_data->_actual_frame.load())+"/"+video_length+" @ "+dec<1>(fps).toStr()+"fps...");
            }
            
        } else if(last_tick.elapsed() > cmn::terminal::progress::interval_seconds()) {
            _data->spinner.set_option(ind::option::PrefixText{"Recording ("+Meta::toStr(_data->_video_frame.load())+")"});
            _data->spinner.tick();
            last_tick.reset();
        }
    });
}

void ConvertScene::deactivate() {
    /// catch early exceptions but finish cleanup first
    std::exception_ptr exception;

    /// we want to know if we had written anything
    Frame_t written_frame;

    try {
        if(_data) {
            if(_data->_segmenter) {
                _data->_segmenter->set_destroy_callback([&written_frame](Frame_t f)
                                                        {
                    written_frame = f;
                });
            }

            GlobalSettings::unregister_callbacks(std::move(_data->callback));

            if(_data->_recorder.recording())
                _data->_recorder.stop_recording(nullptr);

            _data->bar.set_progress(100);
            _data->bar.mark_as_completed();

            _data->spinner.set_option(ind::option::ForegroundColor{ind::Color::green});
            _data->spinner.set_option(ind::option::PrefixText{"✔"});
            _data->spinner.set_option(ind::option::ShowSpinner{false});
            _data->spinner.set_option(ind::option::PostfixText{"Done."});
            _data->spinner.set_progress(100);
            _data->spinner.mark_as_completed();

            _data->_closed_loop.reset();

            _data->_object_blobs.clear();
            _data->_current_data = {};
            _data->dynGUI.clear();
        }

        /// save the last settings used
        auto current_defaults_with_config = GlobalSettings::read([](const auto&, const sprite::Map& with_config) {
            return with_config;
        });
        RecentItems::open(READ_SETTING(source, file::PathArray), current_defaults_with_config);
        
    } catch(...) {
        exception = std::current_exception();
    }

    if(_data
       && _data->_segmenter)
    {
        try {
            _data->_segmenter->force_stop();
        } catch(...) {
            if(not exception)
                exception = std::current_exception();
        }
    }

    if(_data) {
        try {
            _data->check_video_info(true, nullptr);
        } catch(...) {
            if(not exception)
                exception = std::current_exception();
        }
    }

    try {
        if(_on_deactivate)
            _on_deactivate(*this);
        
    } catch(...){
        if(not exception)
            exception = std::current_exception();
    }

    try {
        _data = nullptr;
    } catch(...){
        if(not exception)
            exception = std::current_exception();
    }
    
    WorkProgress::stop();

    if(exception)
        std::rethrow_exception(exception);

    if(not exception && not written_frame.valid()) {
        /// we did not generate any frames. throw to get back to welcome screen
        throw RuntimeError("Conversion did not generate any frames, or we did not receive any callback. Either the process was stopped too early there was a different problem.");
    }
}

void ConvertScene::Data::check_video_info(bool wait, std::set<std::string_view>* result) {
    if(_retrieve_video_info.valid()
       && (wait || cmn::is_future_ready(_retrieve_video_info)))
    {
        try {
            // invalidate existing future and throw away
            if(result) {
                auto r = _retrieve_video_info.get();
                if(r)
                    *result = *r;
                //else
                //    result->clear();
            } else {
                (void)_retrieve_video_info.get();
            }
            
            if(not wait) {
                retry_video_info();
            }
            
        } catch(const std::exception& e) {
            FormatError("There was in error retrieving video info from the future: ", e.what());
        }
    }
}

void ConvertScene::open_video() {
    _data->bar.set_progress(0);
    segmenter().open_video();
    
    _video_info = segmenter().overlayed_video()->source()->info();
    _video_info.length = segmenter().video_length();
    _video_length = segmenter().video_length();
}

void ConvertScene::open_camera() {
    if(detect::detection_type() != detect::ObjectDetectionType::sam3
       && not detect::yolo::valid_model(detect::yolo::current_detect_model_path()))
    {
        SETTING(detect_model) = file::Path(track::detect::yolo::default_model());
    }
    
    if(not GlobalSettings::has_current_default_with_config("save_raw_movie"))
    {
        SETTING(save_raw_movie) = true;
    }
    
    _data->spinner.set_option(ind::option::PrefixText{"Recording"});
    _data->spinner.set_option(ind::option::ShowPercentage{false});
    
    segmenter().open_camera();
    
    _video_info = segmenter().overlayed_video()->source()->info();
    _video_info.length = segmenter().video_length();
    _video_length = segmenter().video_length();
}

glz::generic sprite_map_to_json(const sprite::Map& map) {
    glz::generic json;
    for(auto& key : map.keys()) {
        auto &prop = map.at(key).get();
        json[key] = prop.to_json();
        
    }
    return json;
}

void ConvertScene::activate()  {
    auto start_over = force_start_over.read();

    if(_on_activate)
        _on_activate(*this);

    auto source = READ_SETTING(source, file::PathArray);
    if(READ_SETTING(filename, file::Filename).path().empty()) {
        const auto name = settings::choose_output_name();
        SETTING(filename) = file::Filename(name.path().remove_extension());
    }
    
    if(start_over
       && start_over.value())
    {
        segmenter().start_over().set(true);
    }
    
    Print("Loading source = ", no_quotes(utils::ShortenText(source.toStr(), 1000)));
    try {
        if (settings::is_camera_source(source))
            open_camera();
        else
            open_video();
    }
    catch (const std::exception& ex) {
        FormatExcept(ex.what());
        segmenter().error_stop(ex.what());
        throw;
    }

    if(not _data)
        _data = std::make_unique<Data>();

    _data->skelet = READ_SETTING(detect_skeleton, std::optional<blob::Pose::Skeletons>);
    _data->callback = GlobalSettings::register_callbacks({
        "detect_skeleton"
    }, [this](auto) {
        SceneManager::enqueue([this]() {
            _data->skelet = READ_SETTING(detect_skeleton, std::optional<blob::Pose::Skeletons>);
            _data->_skeletts.clear();
        });
    });

    _data->video_size = _video_info.resolution;
    if(_data->video_size.empty()) {
        _data->video_size = Size2(640,480);
        FormatError("Cannot determine size of the video input. Defaulting to ", _data->video_size, ".");
    }
    
    _data->output_size = _data->_segmenter->output_size();
    const auto detector_size = detect::get_model_image_size(segmenter().overlayed_video()->model_config());
    buffers::TileBuffers::get().set_image_size(compute_tiling_dimensions(
        _data->output_size, detector_size,
        READ_SETTING(detect_tile_target_width, uint16_t),
        READ_SETTING(detect_tile_image, uchar)).second);
    
    window()->set_title(settings::window_title());
    _data->bar.set_progress(0);
    
    SceneManager::enqueue([this](IMGUIBase*, DrawStructure& graph) {
        if(not _data || not _data->_segmenter)
            return;
        if(not _data->_segmenter->output_size().empty())
            graph.set_size(Size2(1024, _data->_segmenter->output_size().height / _data->_segmenter->output_size().width * 1024));
    });
    
    auto range = READ_SETTING(video_conversion_range, Range<long_t>);
    if (range.start == -1 && range.end == -1) {
        if(segmenter().is_finite())
            SETTING(video_conversion_range) = Range<long_t>(0, segmenter().video_length().get());
        else
            SETTING(video_conversion_range) = Range<long_t>(-1,-1);
    }
    else if(range.start >= 0) {
        SETTING(gui_frame) = Frame_t(range.start);
    }
    
    segmenter().start();
    
    auto current_defaults_with_config = GlobalSettings::read([](const auto&, const sprite::Map& with_config) {
        return with_config;
    });
    RecentItems::open(source, current_defaults_with_config);
    
    if(BOOL_SETTING(closed_loop_enable)) {
        _data->_closed_loop = ml::ClosedLoop{};
    }
}

bool ConvertScene::on_global_event(Event e) {
    if(e.type == EventType::KEY
        && e.key.pressed) 
    {
        switch(e.key.code) {
            case Keyboard::T:
                SETTING(gui_show_texts) = not BOOL_SETTING(gui_show_texts);
                break;
                
            case Keyboard::R:
                if(not _data)
                    return true;
                
                if (not _data->_recorder.recording()) {
                    _data->_recorder.start_recording(window(), {});
                }
                else {
                    _data->_recorder.stop_recording(nullptr);
                }
                return true;
            default:
                break; /// we dont need anything else
        }
    }
    return true;
}

bool ConvertScene::Data::fetch_new_data() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        set_thread_name("GUI");
    });
    
    check_video_info(false, &_recovered_error);
    
    bool dirty = false;
    auto&& [data, frame, obj] = _segmenter->grab();
    if(data.image) {
        if(_tmp_store_data.image)
            _segmenter->overlayed_video()->source()->move_back(std::move(_tmp_store_data.image));
        
        _tmp_store_data = std::move(data);
        _tmp_store_frame = std::move(frame);
        _tmp_store_blobs = std::move(obj);
        dirty = true;
        
        std::sort(_tmp_store_blobs.begin(), _tmp_store_blobs.end(), [](auto& A, auto& B) {
            return interleaveBits(A->bounds().center()) < interleaveBits(B->bounds().center());
        });
    }
    
    return dirty;
}

// Helper function to calculate window dimensions
Size2 ConvertScene::calculateWindowSize(const Size2& output_size, const Size2& window_size) {
    auto ratio = output_size.width / output_size.height;
    Size2 wdim;

    if (window_size.width * output_size.height < window_size.height * output_size.width) {
        wdim = Size2(window_size.width, window_size.width / ratio);
    }
    else {
        wdim = Size2(window_size.height * ratio, window_size.height);
    }

    return wdim;
}

// Helper function to draw outlines
void ConvertScene::Data::drawOutlines(DrawStructure&, const Size2&, Vec2) {
    /*if (not _current_data.outlines.empty()) {
        //graph.text(Str(Meta::toStr(_current_data.outlines.size()) + " lines"), attr::Loc(10, 50), attr::Font(0.35), attr::Scale(scale.mul(graph.scale()).reciprocal()));

        ColorWheel wheel;
        for (const auto& v : _current_data.outlines) {
            auto clr = wheel.next();
            graph.line(Line::Points_t{ v }, LineClr{ clr.alpha(150) });
        }
    }*/
}

void ConvertScene::Data::drawBlobs(
    DrawStructure& graph,
    Frame_t frameIndex,
    const detect::yolo::names::map_t& detect_classes,
    const Vec2&, Vec2,
    const std::unordered_map<pv::bid, Identity>& visible_bdx, 
    bool dirty) 
{
    //size_t i = 0;
    size_t untracked = 0;

    auto coords = FindCoord::get();
    std::set<Idx_t> tracked_ids;
    reset_properties();

    auto selected_ids = READ_SETTING(gui_focus_group, std::vector<Idx_t>);
    const bool is_background_subtraction = track::detect::detection_type() == track::detect::ObjectDetectionType::background_subtraction;
    
    std::vector<glz::generic> acc_json;
    _zoom_targets.clear();

    for (auto& blob : _object_blobs) {
        auto bds = blob->bounds();
        bds = coords.convert(BowlRect(bds));

        Idx_t tracked_id;
        Color tracked_color;

        if (contains(visible_bdx, blob->blob_id())) {
            auto id = visible_bdx.at(blob->blob_id());
            tracked_color = id.color();
            tracked_id = id.ID();
        }
        else if (blob->parent_id().valid() && contains(visible_bdx, blob->parent_id()))
        {
            auto id = visible_bdx.at(blob->parent_id());
            tracked_color = id.color();
            tracked_id = id.ID();
        }
        else {
            tracked_color = Gray;
        }

        SegmentationData::Assignment assign{
            .clid = size_t(-1)
        };
        Vec2 first_pose = bds.center();
        blob::Pose pose;

        if (_current_data.frame.index().valid()) {
            if (blob->prediction().valid()) {
                auto pred = blob->prediction();
                assign = {
                    .clid = pred.clid,
                    .p = static_cast<float>(pred.p) / 255.f
                };
                if (pred.pose.size() > 0) {
                    auto& pt = pred.pose.point(0);
                    if(pt.valid()
                        && pt.visible()) 
                    {
                        first_pose = coords.convert(BowlCoord(pt));
                    }
                    
                    pose = pred.pose;
                }
            }
            //else
            //    Print("[draw]4 blob ", blob->blob_id(), " prediction not found...");
        }
        
        auto cname = [&]() -> std::string {
            if(assign.clid == size_t(-1)) {
                return is_background_subtraction
                        ? detect_classes.contains(0)
                            ? (std::string)detect_classes.at(0)
                            : FAST_SETTING(individual_prefix)
                        : "<no prediction>";
            } else if(auto it = detect_classes.find(assign.clid);
                      it != detect_classes.end())
            {
                return (std::string)it->second;
                
            } else {
                return "<unknown:" + Meta::toStr(assign.clid) + ">";
            }
        }();

        glz::generic* tmp = nullptr;

        if (tracked_id.valid()) {
            tmp = &_individual_properties[tracked_id];
            tracked_ids.insert(tracked_id);
        }
        else {
            if (untracked >= _untracked_properties.size()) {
                _untracked_properties.emplace_back();
            }

            if (untracked >= _untracked_gui.size())
                _untracked_gui.emplace_back(new Variable([&, i = untracked](const VarProps&) -> const glz::generic& {
                    //Print("for ", props, " returning value of ", i, " / ", _individual_properties.size());
                    return _untracked_properties.at(i);
                }));

            tmp = &_untracked_properties[untracked++];
        }
        
        bool selected = contains(selected_ids, tracked_id);
        (*tmp)["pose"] = to_json(pose);
        (*tmp)["box"] = to_json(blob->bounds());
        (*tmp)["pos"] = to_json(bds.pos());
        (*tmp)["selected"] = selected;
        (*tmp)["num_pixels"] = blob->num_pixels();
        (*tmp)["bdx"] = to_json(blob->blob_id());
        (*tmp)["center"] = to_json(first_pose);
        (*tmp)["tracked"] = tracked_id.valid() ? true : false;
        (*tmp)["color"] = to_json(tracked_color);
        (*tmp)["fdx"] = to_json(tracked_id);
        (*tmp)["visible"] = true;
        (*tmp)["size"] = to_json(Size2(bds.size()));
        (*tmp)["radius"] = bds.size().length() * 0.5;
        (*tmp)["type"] = std::string(cname);
        (*tmp)["speed"] = 0.f;
        (*tmp)["has_neighbor"] = false;
        //if(Tracker::instance() && Tracker::background())
        //    (*tmp)["px"] = blob->recount(FAST_SETTING(track_threshold), *Tracker::background());
        //else
            (*tmp)["px"] = blob->recount(-1);

        (*tmp)["p"] = assign.p;
        (*tmp)["ps"] = cvt2json(std::vector<std::tuple<double, double, double>>{});
        
        if(tracked_id.valid()
           && selected)
        {
            if(auto it = fish_selected_blobs.find(tracked_id);
               it != fish_selected_blobs.end())
            {
                const BdxAndPred& blob = it->second;
                if(blob.basic_stuff)
                    (*tmp)["speed"] = blob.basic_stuff->centroid.speed<Units::CM_AND_SECONDS>(false);
                (*tmp)["tracklet"] = to_json(blob.tracklet);
                (*tmp)["is_automatic"] = blob.automatic_match;
                (*tmp)["thresholded_size"] = Float2_t(blob.basic_stuff.has_value() ? blob.basic_stuff->thresholded_size : uint64_t(0)) * SQR(FAST_SETTING(cm_per_pixel));
                (*tmp)["px"] = Float2_t(blob.basic_stuff.has_value() ? blob.basic_stuff->thresholded_size : uint64_t(0));
            }
        }
        
        if(not selected_ids.empty()
           && selected_ids.front() == tracked_id)
        {
            _primary_selection = *tmp;
        }
        
        /// save for closed loop
        if(_closed_loop)
            acc_json.push_back(*tmp);

        if (tracked_id.valid() 
            && selected) 
        {
            if (blob) {
                auto bds = blob->bounds();
                _zoom_targets.push_back(bds.pos());
                _zoom_targets.push_back(bds.pos() + bds.size());
                _zoom_targets.push_back(bds.pos() + bds.size().mul(0, 1));
                _zoom_targets.push_back(bds.pos() + bds.size().mul(1, 0));
                _last_bounds[tracked_id] = { frameIndex, bds };
                selected_ids.erase(std::find(selected_ids.begin(), selected_ids.end(), tracked_id));
            }
        }
        
        if(blob && dirty)
            paint_blob_prediction(graph, tracked_color, *blob);
    }

    size_t tracked = 0;
    for (auto& [id, map] : _individual_properties) {
        if(_tracked_properties.size() <= tracked)
            _tracked_properties.emplace_back(&_individual_properties[id]);
        else
            _tracked_properties[tracked] = &_individual_properties[id];

        if (tracked >= _tracked_gui.size())
            _tracked_gui.emplace_back(new Variable([&, i = tracked](const VarProps&) -> const glz::generic& {
                //Print("for ", props, " returning value of ", i, " / ", _individual_properties.size());
                return *_tracked_properties.at(i);
            }));

        tracked++;
    }

    if (untracked < _untracked_gui.size())
        _untracked_gui.resize(untracked);
    if (untracked < _untracked_properties.size())
        _untracked_properties.resize(untracked);
    
    if(tracked < _tracked_properties.size())
        _tracked_properties.resize(tracked);
    if (tracked < _tracked_gui.size())
        _tracked_gui.resize(tracked);

    for (auto s : selected_ids) {
        if (auto it = _last_bounds.find(s);
            it != _last_bounds.end())
        {
            auto& [frame, bds] = it->second;
            _zoom_targets.push_back(bds.pos());
            _zoom_targets.push_back(bds.pos() + bds.size());
            _zoom_targets.push_back(bds.pos() + bds.size().mul(0, 1));
            _zoom_targets.push_back(bds.pos() + bds.size().mul(1, 0));

            if(frameIndex.try_sub(frame) > 10_f) {
                _last_bounds.erase(it);
            }
        }
    }

    if (dirty) {
        _bowl->fit_to_screen(coords.screen_size());
        _bowl->set_target_focus(_zoom_targets);
    }
    
    if(dirty && _closed_loop) {
        std::unique_lock guard{_current_json_mutex};
        //if(frameIndex.valid())
        //    _current_json["frame"] = frameIndex.get();
       // else
            _current_json["frame"] = nullptr;
        _current_json["objects"] = acc_json;
    }
}

void ConvertScene::Data::retry_video_info() {
    _retrieve_video_info = _segmenter->video_recovered_error();
}

dyn::DynamicGUI ConvertScene::Data::init_gui(Base* window) {
    dyn::Context context;
    check_video_info(true, nullptr);
    retry_video_info();

    const auto ffmpeg_fixes = GlobalSettings::read([](const Configuration& config) -> std::pair<std::string, std::string> {
        const auto source = config.at("source").value<file::PathArray>();
        if(source.empty_or_invalid() || settings::is_camera_source(source))
            return {};

        const auto files = file::DataLocation::parse("input", source, &config);
        if(not files.has_single_match() || not files[0].is_regular())
            return {};

        const auto& input = files[0];
        const auto output = "./" + file::Path(input.filename()).remove_extension().str();
        const auto quote = [](std::string_view arg) {
#ifdef _WIN32
            return "'" + utils::find_replace(arg, "'", "''") + "'";
#else
            return "'" + utils::find_replace(arg, "'", "'\\''") + "'";
#endif
        };
        const auto movie = quote(input.str());
        const auto probe = "ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 " + movie;
#ifdef _WIN32
        const auto rate = "$trex_fps = " + probe + "; ";
#else
        const auto rate = "trex_fps=$(" + probe + ") && ";
#endif
        return {
            "ffmpeg -i " + movie + " -c copy " + quote(output + "_fixed.mp4"),
            rate + "ffmpeg -n -i " + movie + " -map 0:v:0 -vf \"settb=1/($trex_fps),setpts=N\" -r \"$trex_fps\""
                + " -fps_mode cfr -c:v libx264 -preset fast -crf 18 -bf 0 " + quote(output + "_cfr.mp4")
        };
    });
    
    context.actions = {
        ActionFunc("terminate", [this](auto) {
            SceneManager::enqueue([&](IMGUIBase*, DrawStructure& graph){
                graph.dialog([&](Dialog::Result result){
                    if(result == Dialog::OKAY) {
                        if (_segmenter)
                            _segmenter->force_stop();
                        else
                            SceneManager::getInstance().set_active("starting-scene");
                    }
                }, "<b>Do you want to stop recording here?</b>\nThe already converted parts of the video will still be saved to <c><cyan>"+(_segmenter ? _segmenter->output_file_path().str() : READ_SETTING(filename, file::Filename).str())+"</cyan></c>.", "End recording", "Yes, stop", "Cancel");
            });
            
        }),
        ActionFunc("set", [](const Action& action) {
            auto name = action.parameters.at(0);
            auto value = action.parameters.at(1);
            if (auto ref = GlobalSettings::write_value<NoType>(name);
                ref.valid())
            {
                ref.get().set_value_from_string(value);
            }
        }),
        ActionFunc("copy_ffmpeg_fix", [ffmpeg_fixes](const Action& action) {
            const auto& ffmpeg_fix = not action.parameters.empty() && action.first() == "retime"
                ? ffmpeg_fixes.second : ffmpeg_fixes.first;
            if(ffmpeg_fix.empty())
                return;

            gui::set_clipboard(ffmpeg_fix);
            SceneManager::enqueue([ffmpeg_fix](auto, DrawStructure& graph) {
                graph.dialog("Copied to clipboard:\n<c><str>"+ffmpeg_fix+"</str></c>");
            });
        }),
        
        ActionFunc("python", [](Action action){
            REQUIRE_EXACTLY(1, action);
            
            try {
                Python::schedule(Python::PackagedTask{
                    ._network = nullptr,
                    ._task = Python::PromisedTask(
                            [action](){
                                Print("Executing: ", no_quotes(util::unescape(action.first())));
                                Python::execute(action.first());
                            }
                        ),
                        ._can_run_before_init = false
                }).get();
                
            } catch(const std::exception& ex) {
                FormatExcept("Caught python exception: ", ex.what());
            }
        })
    };
    context.variables = {
        VarFunc("resizecvt", [this](const VarProps&) -> double {
            if (not _segmenter || not _segmenter->overlayed_video() || not _segmenter->overlayed_video()->source())
                return 0;//throw U_EXCEPTION("No source available.");
            return _segmenter->overlayed_video()->source()->resize_cvt().average_fps.load();
        }),
        VarFunc("sourceframe", [this](const VarProps&) -> double {
            if (not _segmenter || not _segmenter->overlayed_video() || not _segmenter->overlayed_video()->source())
                return 0;
            return _segmenter->overlayed_video()->source()->source_frame().average_fps.load();
        }),
        // End-to-end pipeline FPS (computed from `_fps/_samples`).
        VarFunc("fps", [](const VarProps&) {
            auto fps = AbstractBaseVideoSource::_fps.load();
            auto samples = AbstractBaseVideoSource::_samples.load();
            return samples > 0 ? fps / samples : 0;
        }),
        // Inference/model FPS, reported by the overlayed video (`network_fps()`).
        VarFunc("net_fps", [this](const VarProps&) -> double {
            if (not _segmenter || not _segmenter->overlayed_video())
                return 0;//throw U_EXCEPTION("No source available.");
            return _segmenter->overlayed_video()->network_fps();
        }),
        VarFunc("track_fps", [this](const VarProps&) -> double {
            if (not _segmenter)
                return 0;//throw U_EXCEPTION("No source available.");
            return _segmenter->fps();
        }),
        VarFunc("write_fps", [this](const VarProps&) -> double {
            if (not _segmenter)
                return 0;//throw U_EXCEPTION("No source available.");
            return _segmenter->write_fps();
        }),
        VarFunc("time", [this](const VarProps&) -> float {
            return (_time.load() * 4);
        }),
        // Decode/grab FPS (computed from `_video_fps/_video_samples`).
        VarFunc("vid_fps", [](const VarProps&) {
            auto fps = AbstractBaseVideoSource::_video_fps.load();
            auto samples = AbstractBaseVideoSource::_video_samples.load();
            return samples > 0 ? fps / samples : 0;
        }),
        VarFunc("window_size", [](const VarProps&) -> Vec2 {
            return FindCoord::get().screen_size();
        }),
        VarFunc("mouse", [this](const VarProps&) -> Vec2 {
            return this->_last_mouse;
        }),
        VarFunc("output", [](const VarProps& props) -> file::Path {
            if(props.parameters.empty())
                return file::DataLocation::parse("output", ".");
            return file::DataLocation::parse("output", props.first());
        }),
        VarFunc("output_name", [this](const VarProps& ) -> file::Path {
            if (_segmenter)
                return _segmenter->output_file_path();
            return READ_SETTING(filename, file::Filename).path();
        }),
        VarFunc("source_name", [](const VarProps& ) -> std::string {
            const auto source = READ_SETTING(source, file::PathArray);
            if (const auto expression = source.expression())
                return file::Path(*expression).filename();

            return source.empty() ? std::string{} : source[0].filename();
        }),
        VarFunc("source_folder", [](const VarProps& ) -> file::Path {
            const auto source = READ_SETTING(source, file::PathArray);
            if (const auto expression = source.expression())
                return file::Path(*expression).remove_filename();

            return source.empty() ? file::Path{} : source[0].remove_filename();
        }),
        VarFunc("output_base", [](const VarProps& ) -> file::Path {
            return READ_SETTING(filename, file::Filename).path();
        }),
        VarFunc("output_size", [this](const VarProps&) -> Vec2 {
            if(not _segmenter)
                return Size2{};
            return _segmenter->output_size();
        }),
        VarFunc("gpu_device", [](const VarProps&) -> std::string {
            using namespace default_config;
            auto gpu_torch_device = READ_SETTING(gpu_torch_device, gpu_torch_device_t::Class);
            if (gpu_torch_device == gpu_torch_device_t::cpu) {
                if (utils::contains(utils::lowercase(Python::gpu_name()), "metal")
                    || utils::contains(utils::lowercase(Python::gpu_name()), "cuda")
                    || utils::contains(utils::lowercase(Python::gpu_name()), "nvidia"))
                {
                    return "CPU (" + Python::gpu_name() + ")";
                }
                return "CPU";
            }
            return Python::gpu_name();
        }),
        VarFunc("detect_format", [](const VarProps&) {
            return READ_SETTING(detect_format, detect::ObjectDetectionFormat_t);
        }),
        VarFunc("fish", [](const VarProps&) -> const glz::generic& {
            return fish;
        }),
        VarFunc("precomputed_is_caching", [this](const VarProps&) {
            return _segmenter->is_average_generating();
        }),
        VarFunc("2hud", [](const VarProps& props) {
            auto coords = FindCoord::get();
            auto p = Meta::fromStr<Vec2>(props.parameters.front());
            return coords.convert(BowlCoord(p));
        }),
        VarFunc("2bowl", [](const VarProps& props) {
            auto coords = FindCoord::get();
            auto p = Meta::fromStr<Vec2>(props.parameters.front());
            return coords.convert(HUDCoord(p));
        }),
        VarFunc("average_is_generating", [this](const VarProps&) {
            return _segmenter->is_average_generating();
        }),
        VarFunc("average_percent", [this](const VarProps&) {
            return _segmenter->average_percent();
        }),
        VarFunc("actual_frame", [this](const VarProps&) {
            return _actual_frame.load();
        }),
        VarFunc("video", [](const VarProps&) -> const cmn::VideoInfo& {
            return _video_info;
        }),
        VarFunc("num_tracked", [this](const VarProps&) -> size_t {
            size_t count{0u};
            for(auto &v : _tracked_properties) {
                if(not v || not v->contains("visible") || not v->contains("tracked"))
                    continue;
                if(v->at("tracked").get_boolean() && v->at("visible").get_boolean())
                    ++count;
            }
            return count;
        }),
        VarFunc("inactive_ids", [this](const VarProps&) {
            return _inactive_ids;
        }),
        VarFunc("active_ids", [this](const VarProps&) {
            return _active_ids;
        }),
        VarFunc("fishes", [this](const VarProps&) -> std::vector<std::shared_ptr<VarBase_t>>& {
            return _tracked_gui;
        }),
        VarFunc("untracked", [this](const VarProps&) -> std::vector<std::shared_ptr<VarBase_t>>& {
            return _untracked_gui;
        }),
        VarFunc("primary_selection", [this](const VarProps&) -> const glz::generic& {
            return _primary_selection;
        }),
        VarFunc("tiles", [this](const VarProps&) -> std::vector<Bounds> {
            return std::vector<Bounds>(_current_data.tiles.begin(), _current_data.tiles.end());
        }),
        VarFunc("video_error", [this](const VarProps&) -> std::string {
            auto errors = _recovered_error;
            errors.erase(FfmpegVideoCapture::irregular_timestamps);
            if(errors.empty())
                return "";
            else if(errors.size() == 1)
                return (std::string)*errors.begin();
            return Meta::toStr(errors);
        }),
        VarFunc("video_timestamp_warning", [this](const VarProps&) -> std::string {
            if(_recovered_error.contains(FfmpegVideoCapture::irregular_timestamps))
                return std::string(FfmpegVideoCapture::irregular_timestamps);
            return {};
        }),
        VarFunc("ffmpeg_fix", [ffmpeg_fixes](const VarProps&) {
            return ffmpeg_fixes.first;
        }),
        VarFunc("ffmpeg_retime", [ffmpeg_fixes](const VarProps&) {
            return ffmpeg_fixes.second;
        }),
        VarFunc("is_initializing", [](const VarProps&) {
            return Detection::is_initializing();
        })
    };

    return dyn::DynamicGUI{
        .gui = SceneManager::getInstance().gui_task_queue(),
        .path = "alter_layout.json",
        .context = std::move(context),
        .base = window
    };
}

// Main _draw function
void ConvertScene::_draw(DrawStructure& graph) {
    //bool dirty = fetch_new_data();
    //dirty = true;

    if(window()) {
        FindCoord::set_video(_data->video_size);
    }
    
    _data->draw(false, graph, window());
}

void ConvertScene::Data::draw(bool, DrawStructure& graph, Base* window) {
    fetch_new_data();
    
    if(_recorder.recording()) {
        dt = 1.0 / double(FAST_SETTING(frame_rate));
    } else {
        dt = saturate(timer.elapsed(), 0.001, 1.0);
    }
    _time = _time + dt;
    timer.reset();
    
    auto coords = FindCoord::get();
    if (not _bowl) {
        _bowl = std::make_unique<Bowl>(nullptr);
        _bowl->set_video_aspect_ratio(output_size.width, output_size.height);
        _bowl->fit_to_screen(coords.screen_size());
    }
    
    _last_mouse = graph.mouse_position();
    const auto detect_classes = detect::yolo::names::get_map();

    graph.wrap_object(*_bowl);
    _bowl->update_scaling(dt);

    bool dirty = retrieve_and_prepare_data();
    draw_scene(graph, detect_classes, dirty);
    
    if(_segmenter && _segmenter->tracker())
        _bowl->update(_segmenter->tracker()->frames(), _current_data.frame.index(), graph, coords);
    
    check_gui(graph, window);
}

bool ConvertScene::Data::retrieve_and_prepare_data() {
    if(not _tmp_store_data)
        return false;
    
    assert(last_frame != _tmp_store_data.frame.index());
    //if(last_frame == _current_data.frame.index())
    //    return false;
    
    LockGuard lguard(w_t{}, "drawing", 10);
    if (not lguard.locked()) {
        return false;
    }
    
    /// commit the objects:
    if(_current_data.image)
        _segmenter->overlayed_video()->source()->move_back(std::move(_current_data.image));
    _current_data = std::move(_tmp_store_data);
    _object_blobs = std::move(_tmp_store_blobs);
    _current_frame = std::move(_tmp_store_frame);
    ///
    
    SETTING(gui_frame) = _current_data.frame.index();
    last_frame = _current_data.frame.index();
    
    _active_ids.clear();
    _inactive_ids.clear();
    
    auto a = IndividualManager::active_individuals(last_frame);
    if(a && a.value()) {
        for(auto fish : *a.value()) {
            _active_ids.emplace_back(fish->identity().ID());
        }
    }
    
    IndividualManager::transform_all([this](Idx_t id, auto) {
        if(not contains(_active_ids, id))
            _inactive_ids.emplace_back(id);
    });
    
    using namespace track;
    std::unordered_map<pv::bid, Identity> visible_bdx;
    std::vector<std::vector<Vertex>> lines;
    std::vector<std::tuple<Color, std::vector<Vec2>>> postures;
    const bool output_normalize_midline_data = BOOL_SETTING(output_normalize_midline_data);

    IndividualManager::transform_all([&, frameIndex = _current_data.frame.index()](Idx_t, Individual* fish) {
        if (not fish->has(frameIndex))
            return;
        
        auto p = fish->iterator_for(_current_data.frame.index());
        auto tracklet = p->get();
        Range<Frame_t> tracklet_range;
        
        if(tracklet) {
            auto filters = constraints::local_midline_length(fish, tracklet->range, nullptr);
            filter_cache[fish->identity().ID()] = std::move(filters);
            tracklet_range = tracklet->range;
        }

        auto [basic, posture] = fish->all_stuff(frameIndex);
        
        if(basic) {
            //active_ids.insert(fish->identity().ID());
            
            BdxAndPred blob{
                .bdx = basic->blob.blob_id(),
                .basic_stuff = *basic,
                .automatic_match = fish->is_automatic_match(frameIndex),
                .tracklet = tracklet_range
            };
            if(posture) {
                blob.posture_stuff = posture->clone();
                
                /// this could be optimized by using the posture stuff
                /// in the fixed midline function + SETTING()
                blob.midline = output_normalize_midline_data ? fish->fixed_midline(frameIndex) : fish->calculate_midline_for(*posture);
            }
            
            //blob_selected_fish[blob.bdx] = fish->identity().ID();
            //fish_last_bounds[fish->identity().ID()] = basic->blob.calculate_bounds();
            fish_selected_blobs[fish->identity().ID()] = std::move(blob);
        }
        
        //if (basic->blob.parent_id.valid())
        //    visible_bdx.emplace(basic->blob.parent_id, fish->identity());
        visible_bdx.emplace(basic->blob.blob_id(), fish->identity());
        
        std::vector<Vertex> line;
        fish->iterate_frames(Range(_current_data.frame.index().try_sub(50_f), _current_data.frame.index()), [&](Frame_t, const std::shared_ptr<TrackletInformation>& ptr, const BasicStuff* basic, const PostureStuff*) -> bool
        {
            if (ptr.get() != tracklet) //&& (ptr)->end() != tracklet->start().try_sub(1_f))
                return true;
            auto p = basic->centroid.pos<Units::PX_AND_SECONDS>();//.mul(scale);
            line.push_back(Vertex(p.x, p.y, fish->identity().color()));
            return true;
        });

        lines.emplace_back(std::move(line));
        //graph.vertices(line);
    
        if(posture
           && posture->outline)
        {
            auto pts = posture->outline.uncompress();
            auto p = basic->blob.calculate_bounds().pos();
            for(auto &pt : pts)
                pt += p;
            
            postures.emplace_back(fish->identity().color(), std::move(pts));
            //graph.vertices(pts, fish->identity().color(), PrimitiveType::LineStrip);
        }
    });
    
    _visible_bdx = std::move(visible_bdx);
    _trajectories = std::move(lines);
    _postures = std::move(postures);
    
    update_background_image();
    
    return true;
}

void ConvertScene::Data::update_background_image() {
    if (_current_data.image) {
        if (_background_image->source()
            && _background_image->source()->rows == _current_data.image->rows
            && _background_image->source()->cols == _current_data.image->cols
            && _background_image->source()->dims == 4)
        {
            if (_current_data.image->dims == 3)
                cv::cvtColor(_current_data.image->get(), _background_image->unsafe_get_source().get(), cv::COLOR_BGR2BGRA);
            else
                _current_data.image->get().copyTo(_background_image->unsafe_get_source().get());

            _segmenter->overlayed_video()->source()->move_back(std::move(_current_data.image));
            //OverlayBuffers::put_back(std::move(_current_data.image));
            _background_image->updated_source();
        }
        else {
            auto rgba = Image::Make(_current_data.image->rows,
                _current_data.image->cols, 4);
            if (_current_data.image->dims == 3)
                cv::cvtColor(_current_data.image->get(), rgba->get(), cv::COLOR_BGR2BGRA);
            else
                _current_data.image->get().copyTo(rgba->get());
            _segmenter->overlayed_video()->source()->move_back(std::move(_current_data.image));
            //OverlayBuffers::put_back(std::move(_current_data.image));
            _background_image->set_source(std::move(rgba));
        }

        _current_data.image = nullptr;
        
        if(_closed_loop) {
            _closed_loop->update_loop([this](){
                return frame_info();
            });
        }
    }
}

void ConvertScene::Data::draw_scene(DrawStructure& graph, const detect::yolo::names::map_t& detect_classes, bool dirty) {
    graph.section("video", [&](auto&, Section* section) {
        section->set_size(output_size);
        section->set_pos(_bowl->_current_pos);
        section->set_scale(_bowl->_current_scale);
        
        Transform transform;
        transform.combine(section->global_transform());
        
        FindCoord::set_bowl_transform(transform);
        
        if(not dirty) {
            section->reuse_objects();
            
            drawBlobs(graph, _current_data.frame.index(), detect_classes, _bowl->_current_scale, _bowl->_current_pos, _visible_bdx, dirty);
            return;
        }

        if (_background_image->source()) {
            if(_background_image->source() && _background_image->source()->rows > 0 && _background_image->source()->cols > 0) {
                graph.wrap_object(*_background_image);
            }
        }

        for (auto &box : _current_data.tiles)
            graph.rect(Box(to_bowl(box)), attr::FillClr{Transparent}, attr::LineClr{Red.alpha(200)});
        
        ColorWheel wheel;
        size_t pose_index{ 0 };
        assert(_current_data.keypoints.empty()
               || _current_data.keypoints.size() == _current_data.predictions.size());
        
        const float keypoint_threshold = READ_SETTING_WITH_DEFAULT(detect_keypoint_threshold, Float2_t{0.f});
        for (auto& keypoint : _current_data.keypoints) {
            auto  pose = keypoint.toPose(keypoint_threshold);
            auto &pred = _current_data.predictions.at(pose_index);
            auto skeleton = detect::yolo::names::get_skeleton(pred.clid, skelet);
            if(not skeleton)
                skeleton = blob::Pose::Skeleton();
            
            if (pose_index >= _skeletts.size())
                _skeletts.push_back(std::make_unique<Skelett>(std::move(pose), std::move(*skeleton)));
            else {
                _skeletts[pose_index]->set_skeleton(*skeleton);
                _skeletts[pose_index]->set_pose(std::move(pose));
            }
            _skeletts[pose_index]->set_color(wheel.next());
            graph.wrap_object(*_skeletts[pose_index]);
            pose_index++;
        }
        if(pose_index < _skeletts.size())
            _skeletts.resize(pose_index);

        try {
            drawBlobs(graph, _current_data.frame.index(), detect_classes, _bowl->_current_scale, _bowl->_current_pos, _visible_bdx, dirty);
            
        } catch(const std::exception& e) {
            FormatWarning("Cannot draw blobs: ", e.what());
        }
        
        for(auto &traj : _trajectories) {
            graph.vertices(traj);
        }
        
        for(auto &[color, pts] : _postures) {
            graph.vertices(pts, color, PrimitiveType::LineStrip);
        }
    });
    
    graph.section("menus", [&](auto&, Section*) {
        // GUI exports: current *pipeline* frame, the *source* decode index used for IO,
        // and the *pipeline* index again for convenience.
        _video_info.current_frame_index = _current_data.frame.index();
        _actual_frame = _current_data.frame.source_index();
        _video_frame = _current_data.frame.index();
    });
}


}
