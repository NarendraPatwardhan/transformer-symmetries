/-
A structural theorem, not a claim about a trained floating-point model.
Index a sequence by I and a shared row's feature type by R.  Applying the
same function to each site commutes exactly with any reindexing. LayerNorm,
centered RMS-denominator, RMS normalization and their shared affine maps
are all particular instances. No assumptions on their numerical values
are necessary for this part of the spatial symmetry argument.
-/
namespace TransformerSymmetry
def pointwise {I R S : Type} (f : R → S) (x : I → R) : I → S :=
  fun i => f (x i)

def reindex {I R : Type} (p : I → I) (x : I → R) : I → R :=
  fun i => x (p i)

theorem shared_site_map_commutes {I R S : Type} (f : R → S)
    (p : I → I) (x : I → R) :
    pointwise f (reindex p x) = reindex p (pointwise f x) := rfl

theorem shared_site_composition_commutes {I R S T : Type}
    (f : R → S) (g : S → T) (p : I → I) (x : I → R) :
    pointwise g (pointwise f (reindex p x)) =
      reindex p (pointwise g (pointwise f x)) := rfl

/-- All three rules have the same sitewise equivariance statement,
even when their feature-channel algebra differs. -/
theorem three_normalizers_same_spatial_law {I R : Type}
    (centeredVariance centeredRms uncenteredRms : R → R)
    (p : I → I) (x : I → R) :
    pointwise centeredVariance (reindex p x) = reindex p (pointwise centeredVariance x)
    ∧ pointwise centeredRms (reindex p x) = reindex p (pointwise centeredRms x)
    ∧ pointwise uncenteredRms (reindex p x) = reindex p (pointwise uncenteredRms x) :=
  ⟨shared_site_map_commutes centeredVariance p x,
   shared_site_map_commutes centeredRms p x,
   shared_site_map_commutes uncenteredRms p x⟩
end TransformerSymmetry
