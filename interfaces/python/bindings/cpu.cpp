#include <Python.h>

// Called before importing either implementation. The compiler's x86 runtime
// checks OS support for saving/restoring vector state as well as CPUID bits.
PyMODINIT_FUNC PyInit__cpu() {
    static PyModuleDef def = {PyModuleDef_HEAD_INIT, "_cpu", nullptr, -1, nullptr};
    PyObject* module = PyModule_Create(&def);
    if (!module) return nullptr;
    __builtin_cpu_init();
    const bool available = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (PyModule_AddIntConstant(module, "avx2_fma", available) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
