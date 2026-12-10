#include <Python.h>
#include <string.h>

/* ctypes opens the executable itself and dill looks up the capsule API. */
static char python_process_handle;

/* NumPy skips temporary elision when it cannot identify its native callers. */
int __wrap_backtrace(void **frames, int size)
{
    (void)frames;
    (void)size;
    return 0;
}

extern void *__real_dlopen(const char *file, int mode);
extern void *__real_dlsym(void *handle, const char *name);
extern int __real_dlclose(void *handle);

void *__wrap_dlopen(const char *file, int mode)
{
    if (file == NULL)
        return &python_process_handle;
    return __real_dlopen(file, mode);
}

void *__wrap_dlsym(void *handle, const char *name)
{
    if (handle == &python_process_handle) {
        static const struct {
            const char *name;
            void *address;
        } symbols[] = {
#define PYTHON_SYMBOL(function) {#function, (void *)function}
            PYTHON_SYMBOL(PyCapsule_New),
            PYTHON_SYMBOL(PyCapsule_GetPointer),
            PYTHON_SYMBOL(PyCapsule_GetDestructor),
            PYTHON_SYMBOL(PyCapsule_GetContext),
            PYTHON_SYMBOL(PyCapsule_GetName),
            PYTHON_SYMBOL(PyCapsule_IsValid),
            PYTHON_SYMBOL(PyCapsule_SetContext),
            PYTHON_SYMBOL(PyCapsule_SetDestructor),
            PYTHON_SYMBOL(PyCapsule_SetName),
            PYTHON_SYMBOL(PyCapsule_SetPointer),
#undef PYTHON_SYMBOL
        };
        for (size_t i = 0; i < sizeof(symbols) / sizeof(symbols[0]); ++i) {
            if (strcmp(name, symbols[i].name) == 0)
                return symbols[i].address;
        }
    }
    return __real_dlsym(handle, name);
}

int __wrap_dlclose(void *handle)
{
    if (handle == &python_process_handle)
        return 0;
    return __real_dlclose(handle);
}
