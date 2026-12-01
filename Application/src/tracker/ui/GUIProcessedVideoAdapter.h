#pragma once

#include <commons.pc.h>
#include <gui/ControlsAttributes.h>
#include <core/BlurryVideoLoop.h>
#include <gui/types/Entangled.h>
#include <gui/types/Layout.h>
#include <gui/GuiTypes.h>
#include <file/PathArray.h>
#include <misc/Image.h>
#include <gui/Dispatcher.h>
#include <ui/GUIVideoAdapter.h>

using Alpha = cmn::gui::attr::Alpha;

namespace cmn::gui {

class GUIProcessedVideoAdapter : public GUIVideoAdapter {
public:
    GUIProcessedVideoAdapter(const file::PathArray& array, IMGUIBase* queue, std::function<void(VideoInfo)> callback);
    virtual ~GUIProcessedVideoAdapter();

    void update() override;
    using GUIVideoAdapter::set;
};

namespace detail {
template<>
struct AllowDirectMakeArgs<GUIProcessedVideoAdapter, file::PathArray, IMGUIBase*, std::function<void(VideoInfo)>> : std::true_type {};
}

namespace attr {
CMN_GUI_REGISTER_ATTRIBUTE_MEMBER(GUIProcessedVideoAdapter, Blur);
CMN_GUI_REGISTER_ATTRIBUTE_MEMBER(GUIProcessedVideoAdapter, FrameTime);
CMN_GUI_REGISTER_ATTRIBUTE_MEMBER(GUIProcessedVideoAdapter, Margins);
CMN_GUI_REGISTER_ATTRIBUTE_MEMBER(GUIProcessedVideoAdapter, Alpha);
CMN_GUI_REGISTER_ATTRIBUTE_MEMBER(GUIProcessedVideoAdapter, file::PathArray);
CMN_GUI_REGISTER_ATTRIBUTE_MEMBER(GUIProcessedVideoAdapter, SizeLimit);
}

}
