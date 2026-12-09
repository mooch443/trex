#include "DrawUniqueness.h"
#include <misc/Image.h>
#include <misc/GlobalSettings.h>
#include <gui/Graph.h>
#include <misc/vec2.h>
#include <ui/Coordinates.h>
#include <gui/types/Button.h>
#include <ml/UniquenessProvider.h>

namespace cmn::gui {

struct DrawUniqueness::Data {
    Graph graph{Bounds(50, 100, 800, 400), "uniqueness"};
    Rect hover_rect{attr::Box{0,0,0,0}, FillClr{White.alpha(15)}};
    StaticText _title{attr::Margins{0, 0, 0, 0}};
    Button _close{
        attr::Size{30,30},
        Str{"<sym>✕</sym>"},
        FillClr{100,50,50,150},
        TextClr{White}, Font_t{0.55}, Margins{-5,0,0,0}, Origin{1,0}
    };
    Frame_t frameNr;
    track::UniquenessProvider& _provider;
    std::shared_ptr<const track::UniquenessProvider::Result> _result;

    explicit Data(track::UniquenessProvider& provider)
        : _provider(provider) {}
    void update(Entangled& base);
};

DrawUniqueness::DrawUniqueness(track::UniquenessProvider& provider)
    : _data(std::make_unique<Data>(provider))
{
    _data->graph.set_clickable(false);
    _data->graph.reset_bg();
    on_click([this](Event e){
        if(_data
           && not _data->graph.empty()
           && _data->graph.size().width > 0
           && _data->graph.bounds().contains(Vec2(e.mbutton.x, e.mbutton.y)))
        {
            const auto& range = _data->graph.x_range();
            const auto fraction = (e.mbutton.x - _data->graph.pos().x) / _data->graph.size().width;
            auto frameIndex = saturate(range.start + fraction * range.length(), range.start, range.end);
            if(euclidean_distance(absolute_drag_start(), global_bounds().pos()) < 5)
            {
                //Print("click = ", e.mbutton.x, ", ", e.mbutton.y, " = ", frameIndex);
                SETTING(gui_frame) = Frame_t((uint32_t)frameIndex);
            } else {
                //Print(_data->graph.absolute_drag_start(), " vs. ", _data->graph.pos(), " ", _data->graph.global_bounds());
            }
        }
    });
    on_hover([this](Event e){
        if(not _data)
            return;
        
        _data->hover_rect.set(Box{
            e.hover.x + _data->graph.pos().x,
            _data->graph.pos().y,
            1,
            _data->graph.height()});
    });
    
    _data->_close.on_click([](auto){
        SETTING(gui_show_uniqueness) = false;
    });
    
    set_draggable();
}

DrawUniqueness::~DrawUniqueness() {
    _data->hover_rect.set_parent(nullptr);
    _data->graph.set_parent(nullptr);
    _data->_close.set_parent(nullptr);
    _data = nullptr;
}

void DrawUniqueness::set(Frame_t frame) {
    if(_data->frameNr == frame)
        return;
    _data->frameNr = frame;
    set_content_changed(true);
}

void DrawUniqueness::update() {
    assert(_data);

    OpenContext([this]() {
        try {
            _data->update(*this);
        } catch(const std::exception& e) {
            FormatExcept("Caught exception in DrawUniqueness: ", e.what());
        }
    });
}

void DrawUniqueness::Data::update(Entangled& base) {
#if !COMMONS_NO_PYTHON
    if(not BOOL_SETTING(gui_show_uniqueness)) {
        return;
    }
    
    if(auto result = _provider.request_update();
       _result != result)
    {
        graph.clear();
        _result = std::move(result);
    }
    if(not _result)
        return;

    auto coords = FindCoord::get();
    auto size = Size2(max(500_F, coords.screen_size().width - 300_F), min(coords.screen_size().height - 100_F, 400_F));
    
    {
        auto p = base.pos();
        if(p.x < 0 || p.y < 0) {
            base.set_pos(Vec2(max(p.x, 0), max(p.y, 0)));
        }
        if(auto screen = coords.screen_size();
           p.x + size.width > screen.width
           || p.y + size.height > screen.height)
        {
            Vec2 min_pos = screen - size;
            base.set_pos(min(min_pos, p));
        }
    }
    
    const auto frames = _provider.tracked_range();
    if(frames.end.valid() && not _result->points.empty()) {
        const Rangef range(frames.start.get(), frames.end.get());
        if(graph.empty()
           || graph.x_range() != range
           || not base.size().Equals(size))
        {
            graph.clear();
            const auto& weights = *_result->weights;
            _title.set_txt("<h3>Uniqueness</h3>\n<c>"
                    + (not weights.path().empty()
                        ? utils::ShortenText(weights.path().filename(), 100) + " ("
                            + (weights._model_type.empty() ? "unknown model type" : escape_html(weights._model_type)) + ")"
                        : "")
                            + (weights.uniqueness().value_or(0) > 0
                            ? " (<nr>" + dec<1>(*weights.uniqueness()*100).toStr()+"</nr><i>%</i>)"
                            : "")
                    + "</c>");
            
            graph.set_ranges(range, Rangef(0, 1));
            graph.add_function(Graph::Function("", Graph::Type::DISCRETE, [result = _result](float x) -> float {
                // Each sample supplies the curve value up to the next sampled frame.
                auto it = std::ranges::upper_bound(result->points, x, {}, &Vec2::x);
                if(it == result->points.begin())
                    return GlobalSettings::invalid();
                return std::prev(it)->y;
            }, Cyan));
            graph.add_points("", _result->points);
            graph.set_bounds(Bounds(Vec2(10,_title.height() + _title.pos().y + 10), size - Size2(10 * 2,_title.height() + _title.pos().y + 15)));
        }
        
        graph.set_zero(frameNr.get());
        base.advance_wrap(graph);
        graph.set_scale(base.scale().reciprocal());
        
        _title.set(Loc{15, 15});
        base.advance_wrap(_title);
        base.advance_wrap(_close);
        _close.set(Loc{size.width - 15, 15});
        base.set_size(size);
        
        if(base.hovered()) {
            base.set(FillClr{Black.alpha(200)});
            base.set(LineClr{Color::blend(Green.alpha(100), White.alpha(200)).alpha(200)});
            base.advance_wrap(hover_rect);
        } else {
            base.set(FillClr{Black.alpha(125)});
            base.set(LineClr{White.alpha(200)});
        }
    }
#endif
}

}
