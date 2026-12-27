#include "CarryGraspGeometry.h"
#include "HumanoidInteractionComponent.h"
#include "Components/PrimitiveComponent.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"

bool CarryGrasp::TraceSurface(AActor* Target, const FVector& Start,
	const FVector& End, FHitResult& Hit)
{
	if (!IsValid(Target)) return false;
	TInlineComponentArray<UPrimitiveComponent*> Components;
	Target->GetComponents(Components);
	bool Found = false;
	float Nearest = TNumericLimits<float>::Max();
	for (UPrimitiveComponent* Component : Components)
	{
		if (!IsValid(Component) || !Component->IsQueryCollisionEnabled()) continue;
		FHitResult Candidate;
		FCollisionQueryParams Params(SCENE_QUERY_STAT(CarrySurface), true);
		bool HitSurface = Component->LineTraceComponent(Candidate, Start, End, Params);
		if (!HitSurface)
		{
			Params.bTraceComplex = false;
			HitSurface = Component->LineTraceComponent(Candidate, Start, End, Params);
		}
		if (HitSurface && !Candidate.bStartPenetrating
			&& Candidate.Distance < Nearest)
		{
			Hit = Candidate;
			Nearest = Candidate.Distance;
			Found = true;
		}
	}
	return Found;
}

bool CarryGrasp::FindContacts(AActor* Target, AActor* Humanoid,
	const FVector& Forward, const FCarryInteractionSpec& Spec, FContacts& Out)
{
	if (!IsValid(Target) || !Target->GetWorld()) return false;
	const FBox Bounds = Target->GetComponentsBoundingBox(true);
	if (!Bounds.IsValid) return false;
	const FVector Right = FVector::CrossProduct(FVector::UpVector, Forward).GetSafeNormal();
	const FVector Extent = Bounds.GetExtent();
	const float HalfWidth = FVector::DotProduct(Right.GetAbs(), Extent);
	const float HalfDepth = FVector::DotProduct(Forward.GetAbs(), Extent);
	const bool Side = Spec.HoldDirection == ECarryHoldDirection::Side;
	const float RayLength = Bounds.GetSize().Size() + 20.0f;
	// Test a small deterministic set, once per grasp. Never chase a changing
	// bounding box after attaching, or the contact would slide along the prop.
	for (float DepthShift : {0.0f, -0.2f, 0.2f})
	{
		FVector Center = Bounds.GetCenter()
			- Forward * HalfDepth * (Spec.GripForwardScale + DepthShift);
		Center.Z = Side ? Bounds.Min.Z + FMath::Clamp(
			Spec.GripHeightFromBottomCm > 0.0f ? Spec.GripHeightFromBottomCm
				: Bounds.GetSize().Z * Spec.SideGripHeightFraction,
			2.0f, FMath::Max(2.0f, float(Bounds.GetSize().Z - 2.0f))) : Center.Z;
		bool Valid = true;
		for (int32 Hand = 0; Hand < 2 && Valid; ++Hand)
		{
			const float Sign = Hand == 0 ? -1.0f : 1.0f;
			const FVector Outward = Side ? Right * Sign : -FVector::UpVector;
			const FVector Lane = Side ? Center
				: Center + Right * Sign * HalfWidth * Spec.GripHalfWidthScale;
			FHitResult Hit;
			if (!TraceSurface(Target, Lane + Outward * RayLength,
				Lane - Outward * RayLength, Hit)
				|| FVector::DotProduct(Hit.ImpactNormal, Outward) < 0.65f)
			{
				Valid = false;
				break;
			}
			// A palm needs a patch, not just one lucky ray on an edge. Curved
			// surfaces are allowed within a bounded local normal/height variation.
			const FVector Normal = Hit.ImpactNormal.GetSafeNormal();
			const FVector Tangent = FVector::VectorPlaneProject(Forward, Normal).GetSafeNormal();
			const FVector Across = FVector::CrossProduct(Normal, Tangent).GetSafeNormal();
			TArray<FVector, TInlineAllocator<4>> PatchOffsets;
			// An explicitly authored near-edge side grip cannot have a symmetric
			// forward/backward palm patch: one sample would lie beyond the box edge.
			// Keep the actual surface ray, side normal and vertical patch checks;
			// only omit the impossible depth samples for this authored override.
			if (!Side || FMath::Abs(Spec.GripForwardScale + DepthShift) <= 0.5f)
			{
				PatchOffsets.Add(Tangent * 2.0f);
				PatchOffsets.Add(Tangent * -2.0f);
			}
			PatchOffsets.Add(Across * 2.0f);
			PatchOffsets.Add(Across * -2.0f);
			for (const FVector& Offset : PatchOffsets)
			{
				FHitResult Patch;
				if (!TraceSurface(Target, Hit.ImpactPoint + Offset + Normal * 5.0f,
					Hit.ImpactPoint + Offset - Normal * 5.0f, Patch)
					|| FVector::DotProduct(Patch.ImpactNormal, Normal) < 0.85f
					|| FMath::Abs(FVector::DotProduct(Patch.ImpactPoint - Hit.ImpactPoint, Normal)) > 1.0f)
				{
					Valid = false;
					break;
				}
			}
			FCollisionQueryParams Clearance(SCENE_QUERY_STAT(CarryPalmSpace), false, Humanoid);
			Clearance.AddIgnoredActor(Target);
			if (Valid && Target->GetWorld()->OverlapBlockingTestByChannel(
				Hit.ImpactPoint + Normal * 3.0f, FQuat::Identity, ECC_Pawn,
				FCollisionShape::MakeSphere(2.5f), Clearance)) Valid = false;
			Out.Points[Hand] = Hit.ImpactPoint;
			Out.Normals[Hand] = Normal;
		}
		if (Valid && FVector::Dist(Out.Points[0], Out.Points[1]) >= 8.0f
			&& (!Side || FVector::DotProduct(Out.Normals[0], Out.Normals[1]) < -0.7f)) return true;
	}
	return false;
}
