# Lean 4 proofs of Sections 3 and 4 and Appendices A to E

Lean 4.24.0, Mathlib `f897ebcf72cd16f89ab4577d0c826cd14afaafc7`.

    lake exe cache get
    lake build
    lake env lean scripts/AuditAll.lean

`scripts/AuditAll.lean` prints the axioms of every project declaration. `evidence/`: build log, axiom audit, equation-to-declaration table (`formulas.json`). Eq. (D.9) is not formalized; its conclusion is proved separately (`eq57`).
