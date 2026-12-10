#include <commons.pc.h>
#include <gui/types/Entangled.h>
#include <misc/frame_t.h>

namespace track {
class UniquenessProvider;
}

namespace cmn::gui {

class DrawUniqueness: public Entangled {
    struct Data;
    std::unique_ptr<Data> _data;

public:
    explicit DrawUniqueness(track::UniquenessProvider&);

    /// only exists so i can have a unique_ptr of an undeclared
    /// struct Data:
    ~DrawUniqueness();

    void update() override;
    using Entangled::set;
    void set(Frame_t);
};

}

