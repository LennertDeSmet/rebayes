from ..core.algebras import (
    BooleanAlgebra,
    GodelAlgebra,
    LukasiewiczAlgebra,
    ProductAlgebra,
)
from .relaxation import Anneal, Jitter, Relaxation, Static
from .symbol import FOLTensor, SymbolTensor
from .system import FormalSystem, relaxation_scope

Booleans = FormalSystem("Booleans", BooleanAlgebra, FOLTensor, relaxable=True)
Fuzzy = FormalSystem("Fuzzy(Product)", ProductAlgebra, FOLTensor)
FuzzyLukasiewicz = FormalSystem("Fuzzy(Lukasiewicz)", LukasiewiczAlgebra, FOLTensor)
FuzzyGodel = FormalSystem("Fuzzy(Godel)", GodelAlgebra, FOLTensor)

__all__ = [
    "FormalSystem",
    "SymbolTensor",
    "FOLTensor",
    "relaxation_scope",
    "Relaxation",
    "Static",
    "Anneal",
    "Jitter",
    "Booleans",
    "Fuzzy",
    "FuzzyLukasiewicz",
    "FuzzyGodel",
]
