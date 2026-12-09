#include "DrawPreviewImage.h"
#include <ui/GUICache.h>
#include <gui/Transform.h>
#include <misc/Image.h>
#include <tracking/PPFrame.h>
#include <gui/types/Textfield.h>
#include <gui/types/Dropdown.h>
#include <gui/types/Checkbox.h>
#include <gui/types/SettingsTooltip.h>
#include <core/default_config.h>
#include <ml/VisualIdentification.h>
#include <tracking/LockGuard.h>
#include <tracking/Individual.h>
#include <tracking/TrackletInformation.h>

namespace cmn::gui {
namespace meta {

constexpr double default_element_width = 200;

struct LabeledField {
    gui::derived_ptr<gui::Text> _text;
    std::string _docs;
    //gui::derived_ptr<gui::HorizontalLayout> _joint;
    
    LabeledField(const std::string& name = "")
        : _text(std::make_shared<gui::Text>(Str(name)))
          //_joint(std::make_shared<gui::HorizontalLayout>(std::vector<Layout::Ptr>{_text, _text_field}))
    {
        _text->set_font(Font(0.6f, Style::Bold));
        _text->set_color(White);
    }
    
    virtual ~LabeledField() {}
    
    virtual void add_to(std::vector<Layout::Ptr>& v) {
        v.push_back(_text);
    }
    virtual void update() {}
    virtual std::shared_ptr<Drawable> representative() { return _text.get_smart(); }
};
struct LabeledTextField : public LabeledField {
    gui::derived_ptr<gui::Textfield> _text_field;
    sprite::Reference _ref;
    LabeledTextField(const std::string& name = "");
    void add_to(std::vector<Layout::Ptr>& v) override {
        LabeledField::add_to(v);
        v.push_back(_text_field);
    }
    void update() override;
    std::shared_ptr<Drawable> representative() override { return _text_field.get_smart(); }
};
struct LabeledDropDown : public LabeledField {
    gui::derived_ptr<gui::Dropdown> _dropdown;
    sprite::Reference _ref;
    LabeledDropDown(const std::string& name = "");
    void add_to(std::vector<Layout::Ptr>& v) override {
        LabeledField::add_to(v);
        v.push_back(_dropdown);
    }
    void update() override;
    std::shared_ptr<Drawable> representative() override { return _dropdown.get_smart(); }
};
struct LabeledCheckbox : public LabeledField {
    gui::derived_ptr<gui::Checkbox> _checkbox;
    sprite::Reference _ref;
    LabeledCheckbox(const std::string& name = "");
    void add_to(std::vector<Layout::Ptr>& v) override {
        LabeledField::add_to(v);
        v.push_back(_checkbox);
    }
    void update() override;
    std::shared_ptr<Drawable> representative() override { return _checkbox.get_smart(); }
};

LabeledCheckbox::LabeledCheckbox(const std::string& name)
    : LabeledField(name),
      _checkbox(std::make_shared<gui::Checkbox>(Str{name})),
      _ref(GlobalSettings::get(name))
{
    if(auto doc = GlobalSettings::read_doc(name);
       doc)
    {
        _docs = *doc;
    } else {
        FormatWarning("Cannot find documentation for ", name, ".");
    }
    
    _checkbox->set_checked(_ref.value<bool>());
    _checkbox->set_font(Font(0.7f));

    _checkbox->on_change([this](){
        try {
            _ref.get() = _checkbox->checked();

        } catch(...) {}
    });
}

void LabeledCheckbox::update() {
    _checkbox->set_checked(_ref.value<bool>());
}

LabeledTextField::LabeledTextField(const std::string& name)
    : LabeledField(name),
      _text_field(std::make_shared<gui::Textfield>(Box(0, 0, default_element_width, 28))),
      _ref(GlobalSettings::get(name))
{
    _text_field->set_placeholder(name);
    _text_field->set_font(Font(0.7f));
    
    if(auto doc = GlobalSettings::read_doc(name);
       doc)
    {
        _docs = *doc;
    } else {
        FormatWarning("Cannot find documentation for ", name, ".");
    }

    update();
    _text_field->on_text_changed([this](){
        try {
            _ref.get().set_value_from_string(_text_field->text());

        } catch(...) {}
    });
}

void LabeledTextField::update() {
    auto str = _ref.get().valueString();
    if(str.length() >= 2 && str.front() == '"' && str.back() == '"') {
        str = str.substr(1,str.length()-2);
    }
    _text_field->set_text(str);
}

LabeledDropDown::LabeledDropDown(const std::string& name)
    : LabeledField(name),
      _dropdown(std::make_shared<gui::Dropdown>(Box(0, 0, default_element_width, 28))),
      _ref(GlobalSettings::get(name))
{
    if(auto doc = GlobalSettings::read_doc(name);
       doc)
    {
        _docs = *doc;
    } else {
        FormatWarning("Cannot find documentation for ", name, ".");
    }

    _dropdown->textfield()->set_font(Font(0.7f));
    assert(_ref.get().is_enum());
    std::vector<Dropdown::TextItem> items;
    int index = 0;
    for(auto &name : _ref.get().enum_values()()) {
        items.push_back(Dropdown::TextItem(name, index++));
    }
    _dropdown->set_items(items);
    _dropdown->select_item(Dropdown::RawIndex{narrow_cast<long>(_ref.get().enum_index()())});
    _dropdown->textfield()->set_text(_ref.get().valueString());
    
    _dropdown->on_select([this](auto index, auto) {
        if(not index.valid())
            return;
        
        try {
            _ref.get().set_value_from_string(_ref.get().enum_values()().at((size_t)index.value));
        } catch(...) {}
        
        _dropdown->set_opened(false);
    });
}

void LabeledDropDown::update() {
    _dropdown->select_item(Dropdown::RawIndex{narrow_cast<long>(_ref.get().enum_index()())});
}

}
}

namespace cmn::gui {
namespace DrawPreviewImage {

using namespace default_config;

std::map<std::string, std::unique_ptr<meta::LabeledField>> fields;

struct PreviewData {

    VerticalLayout layout;
    SettingsTooltip tooltip;
    Entangled preview;
    Image raw_buffer;
    cv::Mat mask_buffer, image_buffer;
};

PreviewData& preview_data() {
    static std::unique_ptr<PreviewData> _preview_data = std::make_unique<PreviewData>();
    return *_preview_data;
}

void convert_image_to_rgba(
        Image& image,
        meta_encoding_t::Class from,
        bool is_r3g3b2,
        Image& ptr)
{
    if(image.dims == 4) {
        /// must already be in RGBA format!
        FormatWarning("Null operation since the image is already in 4-channel format!");
        ptr = std::move(image);
        return;
    }
    
    /// make sure we have the right format allocated
    ptr.create(image.rows, image.cols, 4);
    cv::Mat output = ptr.get();
    
    if(from == meta_encoding_t::data::values::binary) {
        from = meta_encoding_t::data::values::gray;
    }
    
    switch(from) {
        case meta_encoding_t::data::values::binary: {
            throw InvalidArgumentException("Cannot convert to rgba from no data.");
            break;
        }
        case meta_encoding_t::data::values::r3g3b2: {
            if(image.channels() == 1) [[likely]] {
                /// got a greyscale r3g3b2 image input -> just convert
                convert_from_r3g3b2<4, 1, true>(image.get(), output);
                return;
                
            } else if(image.channels() == 3) {
                /// got a 3 channel format, so maybe we have a RGB image?
                cv::cvtColor(image.get(), output, cv::COLOR_BGR2BGRA);
                return;
            }
            
            break;
        }
        case meta_encoding_t::data::values::rgb8: {
            if(image.channels() == 3) [[likely]] {
                /// this is the most likely option
                cv::cvtColor(image.get(), output, cv::COLOR_BGR2BGRA);
                return;
                
            } else if(image.channels() == 1) {
                /// likely a grayscale image
                /// but could also be r3g3b2!
                if(is_r3g3b2) {
                    convert_from_r3g3b2<4, 1, true>(image.get(), output);
                } else {
                    cv::cvtColor(image.get(), output, cv::COLOR_GRAY2BGRA);
                }
                return;
            }
            
            break;
        }
        case meta_encoding_t::data::values::gray: {
            if(image.channels() == 3) {
                /// this was likely from a rgb8 image
                cv::cvtColor(image.get(), output, cv::COLOR_BGR2BGRA);
                return;
            } else if(image.channels() == 1) {
                if(is_r3g3b2) {
                    convert_from_r3g3b2<4, 1, true>(image.get(), output);
                } else {
                    cv::cvtColor(image.get(), output, cv::COLOR_GRAY2BGRA);
                }
                return;
            }
            break;
        }
    }
    
    throw InvalidArgumentException("Illegal conversion from ", image, " to RGBA from ", from);
}

std::tuple<Image::Ptr, Vec2> make_image(pv::BlobWeakPtr blob,
                                        const track::Midline* midline,
                                        const track::constraints::FilterCache* filters,
                                        const track::Background* background)
{
    const auto settings = Python::VINetwork::settings();
    const auto normalize = settings.normalization;
    const auto output_shape = settings.image_size;
    auto transform = midline ? midline->transform(normalize) : gui::Transform();
    
    auto &&[buffer, pos] = constraints::diff_image(
        normalize, blob, transform,
        filters ? filters->median_midline_length_px : 0,
        output_shape, background);

    if(not buffer)
        return {nullptr, Vec2{}};
    
    if(buffer->channels() == 4)
        return { std::move(buffer), pos };

    Image::Ptr output = Image::Make(output_shape.height, output_shape.width, 4);
    convert_image_to_rgba(*buffer, Background::meta_encoding(), false, *output);
    return {
        std::move(output),
        pos
    };
}

std::optional<Vec2> make_image_cached(pv::BlobWeakPtr blob,
                const track::Midline* midline,
                const track::constraints::FilterCache* filters,
                const track::Background* background,
                Image& raw_buffer,
                cv::Mat& mask_buffer, cv::Mat& image_buffer,
                Image& rgba_output)
{
    const auto settings = Python::VINetwork::settings();
    const auto normalize = settings.normalization;
    const auto output_shape = settings.image_size;
    auto transform = midline ? midline->transform(normalize) : gui::Transform();
    
    auto pos = constraints::diff_image_cached(mask_buffer, image_buffer, raw_buffer, normalize, blob, transform, filters ? filters->median_midline_length_px : 0, output_shape, background);
    if(not pos)
        return std::nullopt;
    
    convert_image_to_rgba(raw_buffer, Background::meta_encoding(), false, rgba_output);
    return pos;
}

void draw(const Background* average, const PPFrame& pp,Frame_t frame, DrawStructure& graph) {
    if(not BOOL_SETTING(gui_show_individual_preview)) {
        return; //! function is disabled
    }
    
    if(fields.empty()) {
#define ADD_FIELD(TYPE, NAME) fields[NAME] = std::make_unique<meta:: TYPE>(NAME)
        ADD_FIELD(LabeledTextField, "individual_image_size");
        ADD_FIELD(LabeledTextField, "individual_image_scale");
        ADD_FIELD(LabeledDropDown, "individual_image_normalization");
        ADD_FIELD(LabeledCheckbox, "track_background_subtraction");
        ADD_FIELD(LabeledDropDown, "meta_encoding");
        
        std::vector<Layout::Ptr> objects;
        for(auto &[key, obj] : fields)
            obj->add_to(objects);
        preview_data().layout.set_children(objects);
    }
    
    
    static bool first = true;
    
    auto& cache = GUICache::instance();
    Loc offset(5);
    
    /*PPFrame pp;
    try {
        pv::Frame vframe;
        pp.set_index(frame);
        GUI::video_source()->read_frame(vframe, frame);
        Tracker::preprocess_frame(std::move(vframe), pp, nullptr, PPFrame::NeedGrid::NoNeed);
    } catch(const UtilsException& e) {
        UNUSED(e);
#ifndef NDEBUG
        FormatError("DrawPreviewImage failed for frame ", frame, ": ", e.what());
#endif
    }*/
    
    LockGuard guard(ro_t{}, "DrawPreviewImage", 100);
    if(!guard.locked() && !first) {
        graph.wrap_object(preview_data().preview);
        return;
    }
    
    auto size = graph.dialog_window_size();
    
    static StaticText text(Str("Select individuals to preview their images using the settings shown below. Adjusting these settings here will affect <b>visual identification</b>, <b>categorization</b> and <b>tracklet images</b>.\n\nTry to keep images as small as possible, while still capturing all important details."), Loc(offset), SizeLimit(240, 0), Font_t(0.65));
    static Button button(Str("x"), Box(5, 5, 25, 25));
    //button.set_scale(graph.scale().reciprocal());
    offset.x += button.local_bounds().width + 10;
    
    preview_data().preview.update([&](Entangled& e) {
        ExternalImage *ptr{nullptr};
        auto bds = e.add<Text>(Str("Image settings"), offset, TextClr(White.alpha(200)), Font_t(0.75, Style::Bold)/*, Scale(graph.scale().reciprocal())*/)->local_bounds();
        
        offset.y += bds.height + 10;
        offset.x = 5;
        
        if(cache.selected.empty()) {
            text.set_pos(offset);
            //text.set_scale(graph.scale().reciprocal());
            e.advance_wrap(text);
            offset.y += text.local_bounds().height;
            offset.x = 5;
        }
        
        auto lock = cache.lock_individuals();
        for(auto idx : cache.selected) {
            // check whether this id has an image for the current frame
            if(not cache.active_ids.contains(idx))
                continue;
            
            auto it = lock.individuals.find(idx);
            if(it == lock.individuals.end())
                continue;
            
            auto fish = it->second;
            if(!fish->has(frame))
                continue;
            
            auto blob = fish->compressed_blob(frame);
            auto pixels = pp.bdx_to_ptr(blob->blob_id());
            if(!pixels) {
                FormatWarning("Cannot find ", blob->blob_id(), " in frame ", frame, ".");
                continue;
            }
            
            auto midline = fish->midline(frame);
            
            auto tracklet = fish->tracklet_for(frame);
            if(not tracklet)
                U_EXCEPTION("Cannot find tracklet for frame ", frame, " in fish ", idx, " despite finding a blob ", *blob);
            
            auto filters = constraints::local_midline_length(fish, tracklet->range, nullptr);
            auto image = Image::Make();
            auto pos = make_image_cached(pixels, midline.get(), filters.get(), average,
                                         preview_data().raw_buffer,
                                         preview_data().mask_buffer,
                                         preview_data().image_buffer,
                                         *image);
            
            if(!pos || image->empty())
                continue;
            
            auto scale = /*graph.scale().reciprocal().mul*/Vec2(200.0 / image->cols, 200.0 / image->rows);
            ptr = e.add<ExternalImage>(std::move(image), offset, scale);
            
            e.add<Text>(Str(Identity::Temporary(idx).name()), Loc(offset + Vec2(5, 2)), TextClr(White.alpha(200)), Font_t(0.5)/*, Scale(graph.scale().reciprocal())*/);
            
            offset.x += ptr->local_bounds().width + 5;
            if(offset.x >= size.width * 0.25) {
                offset.y += ptr->local_bounds().height + 5;
                offset.x = 5;
            }
        }
        
        if(offset.x > 5) {
            offset.x = 5;
            if(ptr) {
                offset.y += ptr->local_bounds().height + 5;
            }
        }
        
        e.advance_wrap(button);
        
        //preview_data().layout.set_scale(graph.scale().reciprocal());
        preview_data().layout.set_pos(offset);
        e.advance_wrap(preview_data().layout);
    });
    
    preview_data().preview.auto_size({5.0,5.0});
    
    if(first) {
        preview_data().preview.set_pos(graph.dialog_window_size().mul(0.5, 0.4));
        preview_data().preview.set_origin(Vec2(0.5, 0));
        preview_data().preview.set_clickable(true);
        preview_data().preview.set_draggable();
        preview_data().preview.set(FillClr{DarkCyan.exposure(0.5).alpha(100)});
        preview_data().preview.set(LineClr{Red.alpha(50)});
        
        text.set_clickable(false);
        text.set(FillClr{Black.alpha(5)});
        
        button.on_click([](auto){
            SETTING(gui_show_individual_preview) = false;
        });
        button.set_font(Font(0.5, Style::Regular, Align::Center));
        first = false;
    }
    
    graph.wrap_object(preview_data().preview);
    
    for(auto &[k, f] : fields) {
        if(f->representative()
           && f->representative()->hovered())
        {
            preview_data().tooltip.set_other(f->representative());
            preview_data().tooltip.set_parameter(TooltipData{std::string(k)});
            graph.wrap_object(preview_data().tooltip);
            break;
        }
    }
}

}
}
