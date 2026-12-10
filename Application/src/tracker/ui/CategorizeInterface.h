#pragma once

#include <commons.pc.h>
#include <gui/types/Button.h>
#include <gui/types/Layout.h>
#include <gui/types/Textfield.h>
#include <gui/DrawStructure.h>
#include <gui/types/Tooltip.h>
#include <pv.h>
#include <misc/Timer.h>

namespace cmn::gui {
class IMGUIBase;
}

namespace track {
class Tracker;

namespace Categorize {

using namespace cmn::gui;

struct Row;
struct Cell;

struct Interface {
    struct Rows;
    
    static constexpr size_t per_row = 4;
    
    VerticalLayout layout;
    Layout::Ptr desc_text = Layout::Make<StaticText>{};

    Tooltip tooltip{ nullptr, 200 };
    Layout::Ptr stext = nullptr;
    Entangled* selected = nullptr;
    Layout::Ptr apply = Layout::Make<Button>{Str("<sym>✔</sym> Apply"), Box(0, 0, 100, 33), Font_t(0.6)};
    Layout::Ptr load = Layout::Make<Button>{Str("<sym>🗁</sym> Load"), Box(0, 0, 100, 33), Font_t(0.6)};
    Layout::Ptr close = Layout::Make<Button>{Str("<sym>⮿</sym> Hide"), Box(0, 0, 100, 33), Font_t(0.6)};
    Layout::Ptr restart = Layout::Make<Button>{Str("<sym>⮌</sym> Reset all"), Box(0, 0, 100, 33), Font_t(0.6), FillClr{Color::blend(DarkCyan.exposure(0.5).alpha(110), Red.exposure(0.2))}};
    Layout::Ptr reapply = Layout::Make<Button>{Str("<sym>🗘</sym> Reapply"), Box(0, 0, 100, 33), Font_t(0.6)};
    Layout::Ptr train = Layout::Make<Button>{Str("<sym>🖵</sym> Train"), Box(0, 0, 100, 33), Font_t(0.6)};
    Layout::Ptr shuffle = Layout::Make<Button>{Str("<sym>⚄</sym> Shuffle"), Box(0, 0, 100, 33), Font_t(0.6)};
    Layout::Ptr buttons = Layout::Make<HorizontalLayout>{std::vector<Layout::Ptr>{}};

    IMGUIBase *_window{nullptr};
    std::weak_ptr<pv::File> _video;
    std::unique_ptr<Rows> _rows;
    bool _initialized{false};
    bool _asked{false};
    std::mutex rows_mutex;

    static Interface& get();

    void draw(std::weak_ptr<track::Tracker> tracker, const std::weak_ptr<pv::File>& video, IMGUIBase*, DrawStructure& base);
    void clear_probabilities();
    void reset();
    void reshuffle();
    ~Interface();
    
    Interface();
    
    static Rows& rows();
private:
    void init(std::weak_ptr<track::Tracker>, std::weak_ptr<pv::File> video, IMGUIBase*, DrawStructure& base);
    void clear_rows();
    
public:
    Cell* _selected = nullptr;
    bool redrawing = true;
    float previous_max = 100;
    Timer draw_timer;
    Timer timer;
    //Layout::Ptr textfield;
    Rect rect{FillClr{Black.alpha(125)}};
};


}
}
