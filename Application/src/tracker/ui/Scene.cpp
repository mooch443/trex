#include "Scene.h"
#include <gui/Dispatcher.h>
#include <misc/default_settings.h>
#include <gui/types/Layout.h>
#include <gui/DrawStructure.h>
#include <gui/DrawBase.h>
#include <ui/Coordinates.h>
#include <gui/IMGUIBase.h>
#include <ui/WorkProgress.h>
#include <gui/dyn/CTimer.h>

namespace cmn::gui {

IMPLEMENT(SceneManager::_switching_error);

Scene::Scene(Base& window,
             const std::string& name,
             std::function<void(Scene&, DrawStructure& base)> draw)
    : _name(name), _window(&window), _draw(draw)
{

}

Scene::~Scene() {
    deactivate();
}

void Scene::activate() {
#ifndef NDEBUG
    Print("Activating scene ", _name);
#endif
}
void Scene::deactivate() {
#ifndef NDEBUG
    Print("Deactivating scene ", _name);
#endif
}

void Scene::draw(DrawStructure& base) {
    _draw(*this, base);
}

bool Scene::on_global_event(Event) {
    return false;
}

SceneManager& SceneManager::getInstance() {
    static SceneManager* instance = new SceneManager;  // Singleton instance
    return *instance;
}

void SceneManager::install_dispatcher_instance(attr::Dispatcher* dispatcher) {
    attr::Dispatcher::set_instance(dispatcher);
    attr::install_dispatcher_instance(dispatcher);
}

SceneManager::SceneManager()
    : _gui_queue(std::make_unique<GUITaskQueue_t>())
{
    _gui_thread_id = std::this_thread::get_id();
}

void SceneManager::set_active(Scene* scene, std::function<void()> prepare, std::function<void()> activated) {
    auto fn = [this, scene, prepare = std::move(prepare), activated = std::move(activated)]() mutable {
        try {
            if(active_scene == scene)
                return;
            
            /// dont force close dialogs if we dont have a scene
            bool dialogs_closed{active_scene == nullptr};

            if (active_scene
                && active_scene != scene)
            {
                prefixed_print("SceneManager", "Deactivating ", active_scene->name());
                
                if(auto ptr = dynamic_cast<IMGUIBase*>( active_scene->window());
                   ptr != nullptr && ptr->graph() && is_gui_thread())
                {
                    ptr->graph()->close_dialogs();
                    dialogs_closed = true;
                }
                
                try {
                    active_scene->deactivate();
                } catch(const std::exception& ex) {
                    prepare = {};
                    activated = {};

                    prefixed_print("SceneManager", "Scene deactivation failed with ",ex.what(),".");
                    SceneManager::set_switching_error(ex.what());

                    if(fallback_scene && scene)
                        scene = fallback_scene;
                }
                
                {
                    /// tasks across scene boundaries are disallowed
                    //std::unique_lock guard(_mutex);
                    _gui_queue->clear();
                }
            }
            last_active_scene = active_scene;
            active_scene = nullptr;
            if(scene)
                prefixed_print("SceneManager", "Switching to ", scene->name());
            if(prepare)
                prepare();
            
            active_scene = scene;
            
            if(not dialogs_closed) {
                FormatWarning("No gui thread or window found, have to delay dialog destruction to after the scene closed.");
                enqueue([](auto, DrawStructure& graph) {
                    graph.close_dialogs();
                });
            }
            
            if (scene) {
                scene->activate();
            } else
                prefixed_print("SceneManager", "Deactivating.");
            if(activated)
                activated();
            
        } catch(const std::exception& e) {
            prepare = {};
            activated = {};
            SceneManager::set_switching_error(e.what());

            if (SceneManager::getInstance().fallback_scene) {
                SceneManager::getInstance().set_active(SceneManager::getInstance().fallback_scene);
            }
            else {
                prefixed_print("SceneManager", "No fallback scene for error: ", e.what());
            }
        }
    };
    _enqueue(AlwaysAsync{}, std::move(fn));
}

void SceneManager::back_to_default_after([[maybe_unused]] AlwaysAsync, const std::string& error) {
    _enqueue(AlwaysAsync{}, [error](){
        SceneManager::set_switching_error(error);

        if (auto scene = SceneManager::getInstance().fallback_scene) {
            prefixed_print("SceneManager", "Scene failed with ",error,".");
            SceneManager::getInstance().set_active(scene);
        }
        else {
            prefixed_print("SceneManager", "No fallback scene for error: ", error);
        }
    });
}

Scene* SceneManager::last_active() const {
    std::unique_lock guard{_mutex};
    return last_active_scene;
}

void SceneManager::register_scene(Scene* scene) {
    std::unique_lock guard{_mutex};
    _scene_registry[scene->name()] = scene;
}

void SceneManager::unregister_scene(Scene* scene) {
    std::unique_lock guard{_mutex};
    for(auto&[name, s] : _scene_registry) {
        if(s == scene) {
            _scene_registry.erase(name);
            break;
        }
    }
}

void SceneManager::set_active(std::string name, std::function<void()> prepare, std::function<void()> activated) {
    if (name.empty()) {
        if (std::unique_lock guard{ _mutex };
            active_scene) {
            set_active(nullptr, std::move(prepare), std::move(activated));
        }
        return;
    }

    Scene* ptr{ nullptr };

    if (std::unique_lock guard{_mutex};
        _scene_registry.contains(name))
    {
        ptr = _scene_registry.at(name);
    }

    if (ptr) {
        if(ptr != active_scene)
            set_active(ptr, std::move(prepare), std::move(activated));
    }
    else {
        throw std::invalid_argument("Cannot find the given Scene name.");
    }
}

void SceneManager::set_fallback(std::string name) {
    if (name.empty()) {
        fallback_scene = nullptr;
        return;
    }

    Scene* ptr{ nullptr };

    if (std::unique_lock guard{ _mutex };
        _scene_registry.contains(name))
    {
        ptr = _scene_registry.at(name);
    }

    if (ptr) {
        fallback_scene = ptr;
    }
    else {
        throw InvalidArgumentException("Cannot find the given Scene name (",name,").");
    }
}

bool SceneManager::is_scene_registered(std::string name) const {
    Scene* ptr{ nullptr };
    
    if (std::unique_lock guard{_mutex};
        _scene_registry.contains(name))
    {
        ptr = _scene_registry.at(name);
    }
    
    return ptr != nullptr;
}

SceneManager::~SceneManager() {
    clear();
}

void SceneManager::clear() {
    set_active(nullptr);
    
    { /// clear scene registry so the remaining queue items
      /// cant activate a new scene:
        std::unique_lock guard{_mutex};
        _scene_registry.clear();
    }
    
    update_queue();
    _gui_queue = nullptr;
    
    std::unique_lock guard{_mutex};
    active_scene = nullptr;
    fallback_scene = nullptr;
    last_active_scene = nullptr;
    _scene_registry.clear();
    
    while (not _queue.empty()) {
        _queue.pop();
    }
}

void SceneManager::update(IMGUIBase* window, DrawStructure& graph) {
    //FindCoord::set_screen_size(graph, *window);
    if(not _registered_graph
       || not graph.has_event_exception_handler()
       || ::operator!=(_registered_graph.value(), graph.has_event_exception_handler().value()))
    {
        _registered_graph = graph.set_event_exception_handler([](Event e, std::exception_ptr ptr) -> bool{
            try {
                if(ptr)
                    std::rethrow_exception(ptr);
            } catch(const std::exception& ex) {
                FormatExcept("Caught an exception for event ", e.toStr(), ": ", ex.what());
            }
            return false;
        }, std::source_location::current());
    }
    
    update_queue();
    _gui_queue->processTasks(window, graph);
    
    if(window->window_dimensions() != last_resolution
       || window->dpi_scale() != last_dpi)
    {
        last_resolution = window->window_dimensions();
        last_dpi = window->dpi_scale();
        FindCoord::set_screen_size(graph, *window);
    }
    
    try {
        if (active_scene) {
            [[maybe_unused]] CTimer timer{active_scene->name()};
            active_scene->draw(graph);
        }
    }
    catch (const std::exception& e) {
        static const char* msg = nullptr;
        if (msg != e.what()) {
            msg = e.what();
            set_switching_error(e.what());
            //graph.dialog(settings::htmlify(e.what()), "Error");
            //Print("[SceneManager] Error: ", msg);
        }
    }
    
    if (not graph.has_open_dialogs()) {
        auto error_str = switching_error().read();
        if (error_str && not error_str->empty()) {
            graph.dialog(
                settings::htmlify(utils::ShortenText(*error_str, 1000)),
                "Error"
            );
        }
    }
    
    graph.section("loading", [window](DrawStructure& base, auto section) {
        WorkProgress::update(window, base, section, FindCoord::get().screen_size());
    });
}

void SceneManager::update_queue() {
    std::unique_lock guard{_mutex};
    while (not _queue.empty()) {
        auto [scene, f] = std::move(_queue.front());
        _queue.pop();

        if(scene
            && active_scene != scene)
        {
#ifndef NDEBUG
            FormatWarning("Will not execute task for scene ", scene->name(), " as it is no longer active.");
#endif
            continue;
        }
        
        guard.unlock();
        execute_task(std::move(f));
        guard.lock();
    }
}

bool SceneManager::on_global_event(Event event) {
    if(event.type == EventType::WINDOW_RESIZED) {
        _enqueue([](gui::IMGUIBase* base, gui::DrawStructure& graph) {
            FindCoord::set_screen_size(graph, *base);
        });
    }
    
    if(active_scene) {
        return active_scene->on_global_event(event);
    }
    return false;
}

GUITaskQueue_t* SceneManager::gui_task_queue() const {
    return _gui_queue.get();
}

bool SceneManager::is_gui_thread() {
    return not getInstance()._gui_thread_id || std::this_thread::get_id() == getInstance()._gui_thread_id.value();
}

}
