# =============================================================================
# dnnlib.py  --  minimal stand-in for the NVIDIA dnnlib package
# =============================================================================
#
# WHY THIS FILE EXISTS
#   PromoDGDE's generator inherits code from NVIDIA's StyleGAN2-ADA, and two of
#   the inherited files import dnnlib:
#
#       Generator/torch_utils/misc.py        line 7    import dnnlib
#       Generator/torch_utils/persistence.py line 16   import dnnlib
#
#   The dnnlib package is NOT included in the PromoDGDE repository and is NOT
#   declared in its environment.yml. The import therefore fails before any data
#   is read, and the tool as distributed does not run.
#
# WHY A TEN-LINE STAND-IN IS SUFFICIENT, AND HOW THAT WAS ESTABLISHED
#   A search across every Python file in the generator tree -- Generator/*.py,
#   Generator/torch_utils/*.py and Generator/torch_utils/ops/*.py -- finds
#   exactly one name used from the package, in five places:
#
#       misc.py:200        entries.append(dnnlib.EasyDict(mod=mod, outputs=outputs))
#       persistence.py:109 return dnnlib.EasyDict(copy.deepcopy(self._init_kwargs))
#       persistence.py:176 meta = dnnlib.EasyDict(meta)
#       persistence.py:177 meta.state = dnnlib.EasyDict(meta.state)
#       persistence.py:150 (a docstring reference)
#
#   EasyDict is a dictionary whose keys are also reachable as attributes. The
#   implementation below is behaviourally identical to NVIDIA's for that purpose,
#   and being a plain dict subclass it copies, deep-copies and pickles correctly,
#   which persistence.py relies on.
#
#   If any code path ever needs more of dnnlib -- util.open_url, for instance --
#   it will fail loudly with an AttributeError rather than silently misbehave.
#   The Predictor and Optimizer modules were not searched, because they are
#   outside the scope of this comparison.
#
# PLACE THIS FILE IN THE REPOSITORY ROOT, beside Generator/, so that
# "import dnnlib" resolves to it.
# =============================================================================


class EasyDict(dict):
    """A dict whose entries are also accessible as attributes."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name)


# Some StyleGAN2-ADA code reaches for dnnlib.util.EasyDict as well as
# dnnlib.EasyDict. Exposing both costs nothing and removes a class of surprise.
class _Util(object):
    EasyDict = EasyDict


util = _Util()

__all__ = ['EasyDict', 'util']
