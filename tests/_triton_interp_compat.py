"""A prelude for the scripts that run Truestar's generated Triton kernels on Triton's CPU interpreter
(TRITON_INTERPRET=1) in a fresh process.

Triton 3.6's interpreter turns a scalar kernel argument used as a loop bound (``range(0, gs, BK)``)
into an int with ``int(self.handle.data)``, where ``data`` is a one element array; NumPy 2.5 refuses
that ("only 0-dimensional arrays can be converted to Python scalars"), so every interpreter test with
such a loop failed on torch 2.11 / Triton 3.6 before reaching a kernel's arithmetic. Triton 3.9 reads
``int(self.handle.data.squeeze())``. The prelude installs that same conversion on an interpreter whose
source still has the old one; it changes no value (the array holds one element) and does nothing
on an interpreter that squeezes already.
"""

PRELUDE = '''
def _truestar_interp_index():
    import inspect
    import triton.runtime.interpreter as _ti
    try:
        old = "int(self.handle.data))" in inspect.getsource(_ti._patch_lang_tensor)
    except (AttributeError, OSError, TypeError):
        return
    if not old:
        return
    orig = _ti._patch_lang_tensor

    def patched(tensor, scope):
        orig(tensor, scope)
        scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.squeeze()))
    _ti._patch_lang_tensor = patched


_truestar_interp_index()
'''
