// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "HumanoidInteractionLibrary.h"
#include "WalkAnywhereTaskActors.h"
#include "CarryGraspGeometry.h"
#include "HumanoidRig.h"
#include "AnimActionComponent.h"
#include "HumanoidAnimationLibrary.h"
#include "Animation/AnimSequence.h"
#include "NavigationSystem.h"
#include "NavigationPath.h"
#include "Engine/World.h"

#include "Components/PrimitiveComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Components/CapsuleComponent.h"
#include "GameFramework/Actor.h"
#include "GameFramework/Character.h"

UAnimSequence* UHumanoidInteractionLibrary::ResolveInteractionClip(
	AActor* Humanoid, const FString& ClipOrAction, FString& Error)
{
	if (ClipOrAction.StartsWith(TEXT("/")))
	{
		if (auto* Clip = LoadObject<UAnimSequence>(nullptr, *ClipOrAction)) return Clip;
		Error = FString::Printf(TEXT("Interaction animation could not be loaded: %s"), *ClipOrAction);
		return nullptr;
	}
	if (auto* Actions = UHumanoidAnimationLibrary::GetOrCreate(Humanoid))
		return Actions->LoadSequence(ClipOrAction, Error);
	Error = TEXT("Interaction animation catalog unavailable");
	return nullptr;
}

FName UHumanoidInteractionLibrary::ResolveHumanoidBone(
	const USkeletalMeshComponent* Mesh, FName Role)
{
	const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	return Asset ? HumanoidRig::ResolveBone(*Asset, Role) : NAME_None;
}

namespace
{
	FPushApproachResult ComputeLinearApproach(
		AActor* Humanoid, AActor* Target, const FPushInteractionSpec& Spec,
		const bool bPull)
	{
		FPushApproachResult Result;
		if (!IsValid(Humanoid) || !IsValid(Target) || Humanoid == Target)
		{
			Result.Error = TEXT("Humanoid and interaction target must be distinct valid actors");
			return Result;
		}
		FVector Direction = Spec.bUseDestination
			? Spec.Destination - Target->GetActorLocation()
			: Spec.PushDirection;
		Direction.Z = 0.0f;
		if (!Direction.Normalize())
		{
			Result.Error = Spec.bUseDestination
				? TEXT("Interaction target is already at the destination")
				: TEXT("Interaction direction must have a non-zero horizontal component");
			return Result;
		}
		if (Spec.StandOffCm < 0.0f || Spec.DestinationToleranceCm < 0.0f)
		{
			Result.Error = TEXT("Interaction stand-off and destination tolerance cannot be negative");
			return Result;
		}
		const FBox Bounds = Target->GetComponentsBoundingBox(true);
		if (!Bounds.IsValid)
		{
			Result.Error = TEXT("Interaction target has no valid component bounds");
			return Result;
		}

		float EffectiveStandOff = Spec.StandOffCm;
		const USkeletalMeshComponent* Mesh = Humanoid->FindComponentByClass<USkeletalMeshComponent>();
		const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
		if (Asset)
		{
			float ShoulderHeight = 0.0f;
			float ShorterReach = TNumericLimits<float>::Max();
			int32 MeasuredArms = 0;
			for (const bool bLeft : {true, false})
			{
				const FName Shoulder = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("shoulder")));
				const FName Elbow = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("elbow")));
				const FName Wrist = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("wrist")));
				if (Shoulder.IsNone() || Elbow.IsNone() || Wrist.IsNone()) continue;
				const FVector A = Mesh->GetSocketLocation(Shoulder);
				const FVector B = Mesh->GetSocketLocation(Elbow);
				const FVector C = Mesh->GetSocketLocation(Wrist);
				const float Reach = FVector::Distance(A, B) + FVector::Distance(B, C);
				if (Reach <= KINDA_SMALL_NUMBER) continue;
				ShorterReach = FMath::Min(ShorterReach, Reach);
				ShoulderHeight += A.Z;
				++MeasuredArms;
			}
			if (MeasuredArms == 2)
			{
				if (bPull)
				{
					// Reserve some extension for height and lateral reach. Capsule
					// clearance limits how close any body can approach the contact.
					const ACharacter* Character = Cast<ACharacter>(Humanoid);
					const UCapsuleComponent* Capsule = Character ? Character->GetCapsuleComponent() : nullptr;
					const float Clearance = Capsule ? Capsule->GetScaledCapsuleRadius() + 1.0f : 0.0f;
					EffectiveStandOff = FMath::Min(EffectiveStandOff, FMath::Max(Clearance, .85f * ShorterReach));
				}
				else
				{
					const float ContactZ = Spec.ContactHeightCm >= 0 ? Bounds.Min.Z + Spec.ContactHeightCm
						: FMath::Lerp(Bounds.Min.Z, Bounds.Max.Z, .8);
					EffectiveStandOff += FMath::Clamp(ShoulderHeight * .5f - ContactZ - 40.0f, 0.0f, 15.0f);
				}
			}
		}

		const FVector Extent = Bounds.GetExtent();
		const float DirectionalExtent = FMath::Abs(Direction.X) * Extent.X
			+ FMath::Abs(Direction.Y) * Extent.Y;
		// Push stands behind the target. Pull stands ahead of it and faces back
		// toward the target while travelling backwards along Direction.
		Result.Location = Bounds.GetCenter()
			+ Direction * (bPull ? 1.0f : -1.0f)
				* (DirectionalExtent + EffectiveStandOff);
		if (bPull)
		{
			// Base pull stance on the actual forward contact primitive. A
			// protruding grip must move the humanoid back by its protrusion;
			// cabinet bounds alone lose this meaning on compound objects.
			float FurthestContact = -TNumericLimits<float>::Max();
			TInlineComponentArray<UPrimitiveComponent*> Primitives;
			Target->GetComponents(Primitives);
			const FCollisionQueryParams QueryParams(
				SCENE_QUERY_STAT(PullApproachSurface), true, Humanoid);
			for (UPrimitiveComponent* Primitive : Primitives)
			{
				if (!IsValid(Primitive) || !Primitive->IsQueryCollisionEnabled()) continue;
				const FVector Center = Primitive->Bounds.Origin;
				FHitResult Hit;
				if (!Primitive->LineTraceComponent(Hit,
					Center + Direction * 1000.0f,
					Center - Direction * 1000.0f, QueryParams)) continue;
				const float AlongTravel = FVector::DotProduct(Hit.ImpactPoint, Direction);
				if (AlongTravel > FurthestContact)
				{
					FurthestContact = AlongTravel;
					Result.Location = Hit.ImpactPoint + Direction * EffectiveStandOff;
				}
			}
		}
		Result.Location.Z = Humanoid->GetActorLocation().Z;
		Result.PushDirection = Direction;
		Result.bValid = true;
		return Result;
	}

	FPushApproachResult ComputeFacingApproach(
		AActor* Humanoid, AActor* Target, const float StandOffCm,
		const TCHAR* InteractionLabel)
	{
		FPushApproachResult Result;
		if (!IsValid(Humanoid) || !IsValid(Target) || Humanoid == Target)
		{
			Result.Error = FString::Printf(TEXT("Humanoid and %s target must be distinct valid actors"),
				InteractionLabel);
			return Result;
		}
		if (!FMath::IsFinite(StandOffCm) || StandOffCm <= 0.0f)
		{
			Result.Error = FString::Printf(TEXT("%s stand-off must be finite and positive"),
				InteractionLabel);
			return Result;
		}
		const FBox Bounds = Target->GetComponentsBoundingBox(true);
		if (!Bounds.IsValid)
		{
			Result.Error = FString::Printf(TEXT("%s target has no valid component bounds"),
				InteractionLabel);
			return Result;
		}
		FVector Direction = Bounds.GetCenter() - Humanoid->GetActorLocation();
		Direction.Z = 0.0f;
		if (!Direction.Normalize())
		{
			Direction = Humanoid->GetActorForwardVector().GetSafeNormal2D();
		}
		if (Direction.IsNearlyZero()) Direction = FVector::ForwardVector;
		const FVector Extent = Bounds.GetExtent();
		const float DirectionalExtent = FMath::Abs(Direction.X) * Extent.X
			+ FMath::Abs(Direction.Y) * Extent.Y;
		Result.Location = Bounds.GetCenter()
			- Direction * (DirectionalExtent + StandOffCm);
		Result.Location.Z = Humanoid->GetActorLocation().Z;
		Result.PushDirection = Direction;
		Result.bValid = true;
		return Result;
	}
}

FPushApproachResult UHumanoidInteractionLibrary::ComputePushApproach(
	AActor* Humanoid, AActor* Target, const FPushInteractionSpec& Spec)
{
	return ComputeLinearApproach(Humanoid, Target, Spec, false);
}

FPushApproachResult UHumanoidInteractionLibrary::ComputePullApproach(
	AActor* Humanoid, AActor* Target, const FPullInteractionSpec& Spec)
{
	return ComputeLinearApproach(Humanoid, Target, Spec, true);
}

FPushApproachResult UHumanoidInteractionLibrary::ComputeCarryApproach(
	AActor* Humanoid, AActor* Target, const FCarryInteractionSpec& Spec)
{
	FPushApproachResult Result;
	if (!IsValid(Humanoid) || !IsValid(Target) || Humanoid == Target)
	{
		Result.Error = TEXT("Humanoid and carry target must be distinct valid actors");
		return Result;
	}
	FVector Direction = Spec.bUseDestination
		? Spec.Destination - Target->GetActorLocation()
		: Target->GetActorLocation() - Humanoid->GetActorLocation();
	Direction.Z = 0.0f;
	if (!Direction.Normalize())
	{
		Direction = Humanoid->GetActorForwardVector().GetSafeNormal2D();
	}
	const FBox Bounds = Target->GetComponentsBoundingBox(true);
	if (!Bounds.IsValid || Spec.StandOffCm < 0.0f)
	{
		Result.Error = TEXT("Carry target has invalid bounds or stand-off");
		return Result;
	}
	const ACharacter* Character = Cast<ACharacter>(Humanoid);
	const UCapsuleComponent* Capsule = Character ? Character->GetCapsuleComponent() : nullptr;
	UWorld* World = Humanoid->GetWorld();
	UNavigationSystemV1* Nav = World ? FNavigationSystem::GetCurrent<UNavigationSystemV1>(World) : nullptr;
	if (!Capsule || !Nav)
	{
		Result.Error = TEXT("Carry approach requires a character capsule and NavMesh");
		return Result;
	}
	const FVector Foot = Humanoid->GetActorLocation() - FVector::UpVector * Capsule->GetScaledCapsuleHalfHeight();
	const ANavigationData* NavData = Nav->GetNavDataForProps(
		Character->GetNavAgentPropertiesRef(), Foot);
	if (!NavData)
		NavData = Nav->GetDefaultNavDataInstance(FNavigationSystem::DontCreate);
	const FVector Desired = Direction;
	const FVector ObjectX = Target->GetActorForwardVector().GetSafeNormal2D();
	const FVector ObjectY = Target->GetActorRightVector().GetSafeNormal2D();
	// Only face-on box stances; keep the existing clearance and path checks.
	const TArray<FVector> Directions = {ObjectX, -ObjectX, ObjectY, -ObjectY};
	float BestCost = TNumericLimits<float>::Max();
    // Surface-valid palm contacts do not guarantee a clear forearm entry.
    // Prefer an existing face where each wrist can stay near/outside the box
    // while the palm supports the selected center contact. Measure the same
    // anatomical offset used by StartCarryInternal; do not key this to box yaw.
    float PalmReach[2] = {0.0f, 0.0f};
    bool bRankWristCorridor = Spec.Mode == EHumanoidInteractionMode::Animation
        && Spec.HoldDirection == ECarryHoldDirection::Bottom;
    const USkeletalMeshComponent* Mesh = Character->GetMesh();
    if (bRankWristCorridor && Mesh)
    {
        for (int32 Hand = 0; Hand < 2; ++Hand)
        {
            const TCHAR* Side = Hand == 0 ? TEXT("left") : TEXT("right");
            const FName Wrist(*FString::Printf(TEXT("%s_wrist"), Side));
            bool bHaveBones = Mesh->GetBoneIndex(Wrist) != INDEX_NONE;
            FVector Knuckles = FVector::ZeroVector;
            for (const TCHAR* Finger : {TEXT("index1"), TEXT("middle1"), TEXT("ring1"), TEXT("pinky1")})
            {
                const FName Bone(*FString::Printf(TEXT("%s_%s"), Side, Finger));
                bHaveBones &= Mesh->GetBoneIndex(Bone) != INDEX_NONE;
                Knuckles += Mesh->GetBoneLocation(Bone, EBoneSpaces::WorldSpace);
            }
            bRankWristCorridor &= bHaveBones;
            if (bHaveBones)
                PalmReach[Hand] = FVector::Distance(Mesh->GetBoneLocation(Wrist,
                    EBoneSpaces::WorldSpace), Knuckles * 0.25f) + 3.0f;
        }
    }
    else bRankWristCorridor = false;
    bool bBestWristCorridor = false;
	int32 SurfaceCount = 0, StanceCount = 0, ProjectionCount = 0, SweepCount = 0, PathCount = 0;
	int32 WideProjectionCount = 0;
	float MinWideProjectionDistance = TNumericLimits<float>::Max();
	FVector LastStand = FVector::ZeroVector;
	FCollisionQueryParams Params(SCENE_QUERY_STAT(CarryStance), false, Humanoid);
	const FCollisionShape Shape = FCollisionShape::MakeCapsule(
		FMath::Max(1.0f, Capsule->GetScaledCapsuleRadius() - 1.0f),
		FMath::Max(1.0f, Capsule->GetScaledCapsuleHalfHeight() - 2.0f));
	for (const FVector& CandidateDirection : Directions)
	{
		if (CandidateDirection.IsNearlyZero()) continue;
		CarryGrasp::FContacts Contacts;
		if (!CarryGrasp::FindContacts(Target, Humanoid, CandidateDirection, Spec, Contacts)) continue;
		++SurfaceCount;
		FHitResult Face;
		const float RayLength = Bounds.GetSize().Size() + 20.0f;
		if (!CarryGrasp::TraceSurface(Target, Bounds.GetCenter() - CandidateDirection * RayLength,
			Bounds.GetCenter() + CandidateDirection * RayLength, Face)) continue;
		FVector Stand = Face.ImpactPoint - CandidateDirection * FMath::Max(
			Spec.StandOffCm, Capsule->GetScaledCapsuleRadius() + 1.0f);
		Stand.Z = Humanoid->GetActorLocation().Z;
		LastStand = Stand;
		if (World->OverlapBlockingTestByChannel(Stand, FQuat::Identity, ECC_Pawn, Shape, Params)) continue;
		++StanceCount;
		FNavLocation Projected;
		const FVector QueryPoint(Stand.X, Stand.Y, Foot.Z);
		bool bProjected = NavData && Nav->ProjectPointToNavigation(
			QueryPoint, Projected, FVector(60.0f, 60.0f, 45.0f), NavData);
		if (!bProjected && NavData)
		{
			FNavLocation WideProjected;
			if (Nav->ProjectPointToNavigation(QueryPoint, WideProjected,
				FVector(250.0f, 250.0f, 200.0f), NavData))
			{
				++WideProjectionCount;
				const float WideDistance = FVector::Dist2D(WideProjected.Location, Stand);
				MinWideProjectionDistance = FMath::Min(MinWideProjectionDistance, WideDistance);
				if (WideDistance <= 60.0f)
				{
					Projected = WideProjected;
					bProjected = true;
				}
			}
		}
		if (!bProjected || FVector::Dist2D(Projected.Location, Stand) > 60.0f) continue;
		++ProjectionCount;
		FHitResult Sweep;
		const FVector NavStand = Projected.Location + FVector::UpVector * Capsule->GetScaledCapsuleHalfHeight();
		if (World->SweepSingleByChannel(Sweep, NavStand, Stand, FQuat::Identity,
			ECC_Pawn, Shape, Params)) continue;
		++SweepCount;
		UNavigationPath* Path = Nav->FindPathToLocationSynchronously(World,
			Foot, Projected.Location, Humanoid);
		if (!Path || !Path->IsValid() || Path->IsPartial()) continue;
		++PathCount;
		float PathLength = 0.0f;
		for (int32 Index = 1; Index < Path->PathPoints.Num(); ++Index)
			PathLength += FVector::Distance(Path->PathPoints[Index - 1], Path->PathPoints[Index]);
		// Reject layouts wider/deeper than two normal arms can bridge even with
		// bounded torso compensation. Runtime solves the actual skeletal reach.
		const FVector Mid = 0.5f * (Contacts.Points[0] + Contacts.Points[1]);
		const FVector Right = FVector::CrossProduct(FVector::UpVector, CandidateDirection);
		if (FVector::Dist2D(Contacts.Points[0], Contacts.Points[1]) > 95.0f
			|| FVector::DotProduct(Mid - Stand, CandidateDirection) > 75.0f) continue;
		const float Cost = PathLength + 25.0f * (1.0f - FVector::DotProduct(CandidateDirection, Desired))
			+ 10.0f * (1.0f - FVector::DotProduct(CandidateDirection, Humanoid->GetActorForwardVector()));
        bool bWristCorridor = true;
        if (bRankWristCorridor)
        {
            // This is a planning preference, not a hard reach rejection. The
            // existing skin solver can retract a fitted wrist by at most 5 cm;
            // it still owns the exact contact/collision decision at runtime.
            constexpr float AvailableWristRetractionCm = 5.0f;
            for (int32 Hand = 0; Hand < 2; ++Hand)
            {
                const float Insertion = FVector::DotProduct(
                    Contacts.Points[Hand] - Face.ImpactPoint, CandidateDirection);
                bWristCorridor &= Insertion <= PalmReach[Hand] + AvailableWristRetractionCm;
            }
        }
        if (BestCost == TNumericLimits<float>::Max()
            || (bWristCorridor && !bBestWristCorridor)
            || (bWristCorridor == bBestWristCorridor && Cost < BestCost))
        {
            BestCost = Cost;
            bBestWristCorridor = bWristCorridor;
            Result.Location = Stand;
            Result.PushDirection = CandidateDirection;
        }
	}
	if (BestCost == TNumericLimits<float>::Max())
	{
		const float WideDistance = MinWideProjectionDistance == TNumericLimits<float>::Max()
			? -1.0f : MinWideProjectionDistance;
		Result.Error = FString::Printf(TEXT("No reachable carry stance (surface=%d stance=%d nav=%d sweep=%d path=%d nav_data=%s foot=%s last_stand=%s wide=%d min_wide_2d=%.1f)"),
			SurfaceCount, StanceCount, ProjectionCount, SweepCount, PathCount,
			*GetNameSafe(NavData), *Foot.ToCompactString(), *LastStand.ToCompactString(),
			WideProjectionCount, WideDistance);
		return Result;
	}
	Result.bValid = true;
	return Result;
}

FPushApproachResult UHumanoidInteractionLibrary::ComputeKickApproach(
	AActor* Humanoid, AActor* Target, const FKickInteractionSpec& Spec)
{
	FPushApproachResult Result;
	if (!IsValid(Humanoid) || !IsValid(Target) || Humanoid == Target)
	{
		Result.Error = TEXT("Humanoid and kick target must be distinct valid actors");
		return Result;
	}
	FVector Direction = Target->GetActorLocation() - Humanoid->GetActorLocation();
	Direction.Z = 0.0f;
	if (!Direction.Normalize())
	{
		Direction = Humanoid->GetActorForwardVector().GetSafeNormal2D();
	}
	const FBox Bounds = Target->GetComponentsBoundingBox(true);
	if (!Bounds.IsValid || !FMath::IsFinite(Spec.StandOffCm)
		|| Spec.StandOffCm <= 0.0f)
	{
		Result.Error = TEXT("Kick target has invalid bounds or stand-off");
		return Result;
	}
	const FVector Extent = Bounds.GetExtent();
	const float DirectionalExtent = FMath::Abs(Direction.X) * Extent.X
		+ FMath::Abs(Direction.Y) * Extent.Y;
	Result.Location = Bounds.GetCenter()
		- Direction * (DirectionalExtent + Spec.StandOffCm);
	Result.Location.Z = Humanoid->GetActorLocation().Z;
	Result.PushDirection = Direction;
	Result.bValid = true;
	return Result;
}

FPushApproachResult UHumanoidInteractionLibrary::ComputeBoxingApproach(
	AActor* Humanoid, AActor* Target, const FBoxingInteractionSpec& Spec)
{
	return ComputeFacingApproach(Humanoid, Target, Spec.StandOffCm, TEXT("boxing"));
}

FPushApproachResult UHumanoidInteractionLibrary::ComputePressButtonApproach(
	AActor* Humanoid, AActor* Target, const FPressButtonInteractionSpec& Spec)
{
	FPushApproachResult Result;
	const AWalkAnywhereButton* Button = Cast<AWalkAnywhereButton>(Target);
	if (!IsValid(Humanoid) || !IsValid(Button) || Humanoid == Target)
	{
		Result.Error = TEXT("Press-button target must be an AWalkAnywhereButton distinct from the humanoid");
		return Result;
	}
	if (!FMath::IsFinite(Spec.StandOffCm) || Spec.StandOffCm <= 0.0f)
	{
		Result.Error = TEXT("Press-button stand-off must be finite and positive");
		return Result;
	}
	const FVector PressDirection = Button->GetPressDirectionWorld().GetSafeNormal2D();
	if (PressDirection.IsNearlyZero())
	{
		Result.Error = TEXT("Button has no valid horizontal press direction");
		return Result;
	}
	const FVector Contact = Button->GetContactWorldLocation();
	float StandOffCm = Spec.StandOffCm;
	if (Spec.bAutoFitStandOff)
	{
		const USkeletalMeshComponent* Mesh = Humanoid->FindComponentByClass<USkeletalMeshComponent>();
		HumanoidRig::FPressContact Hand;
		if (!Mesh || !HumanoidRig::ResolvePressContact(*Mesh, !Spec.bRightHand, Hand))
		{
			Result.Error = TEXT("Button requires a fingertip binding or measurable hand geometry");
			return Result;
		}
		const auto ArmBone = [&](const TCHAR* Role) {
			return ResolveHumanoidBone(Mesh, HumanoidRig::SidedRole(!Spec.bRightHand, Role));
		};
		// Plan from the same frozen action pose that will drive the press.
		// A navigation pose can put the selected shoulder several cm away.
		UAnimSequence* Clip = ResolveInteractionClip(Humanoid, Spec.AnimationAsset, Result.Error);
		if (!Clip) return Result;
		const USkeletalMesh* Asset = Mesh->GetSkeletalMeshAsset();
		const float PoseTime = FMath::Min(1.f / 30.f, Clip->GetPlayLength());
		const FVector ClipForward = HumanoidRig::ResolveClipForward(*Asset, *Clip, 0.f, Clip->GetPlayLength() * .1f);
		FRotator MeshRotation = Mesh->GetRelativeRotation();
		if (!ClipForward.IsNearlyZero()) MeshRotation.Yaw = -ClipForward.Rotation().Yaw;
		const FQuat Facing = PressDirection.Rotation().Quaternion();
		const FTransform ComponentAtStance(Facing * MeshRotation.Quaternion(),
			Facing.RotateVector(Humanoid->GetActorScale3D() * Mesh->GetRelativeLocation()), Mesh->GetComponentScale());
		const auto Sample = [&](const TCHAR* Role, FTransform& Out)
		{
			return HumanoidRig::SampleAnchoredBoneWorld(*Asset, *Clip, ArmBone(Role), PoseTime, ComponentAtStance, Out);
		};
		FTransform Shoulder, Elbow, Wrist;
		if (!Sample(TEXT("shoulder"), Shoulder) || !Sample(TEXT("elbow"), Elbow) || !Sample(TEXT("wrist"), Wrist))
		{
			Result.Error = TEXT("Button animation has no compatible shoulder, elbow or wrist");
			return Result;
		}
		const FVector ShoulderOffset = Shoulder.GetLocation();
		const float ChainLength = FVector::Distance(Elbow.GetLocation(), ShoulderOffset)
			+ FVector::Distance(Wrist.GetLocation(), Elbow.GetLocation());
		const float WristBackoff = FMath::Max(Hand.WristReachCm, Spec.PalmSurfaceOffsetCm + Spec.IndexFingerReachCm);
		const float HeightDelta = Contact.Z - Humanoid->GetActorLocation().Z - ShoulderOffset.Z;
		const float PreferredReach = Spec.PreferredArmExtension * ChainLength;
		const float HorizontalReach = FMath::Sqrt(FMath::Max(0.f, FMath::Square(PreferredReach) - FMath::Square(HeightDelta)));
		const FVector Lateral(-PressDirection.Y, PressDirection.X, 0.);
		StandOffCm = FMath::Max(StandOffCm, float(FVector::DotProduct(ShoulderOffset, PressDirection))
			+ WristBackoff + HorizontalReach - Button->GetPressTravelCm());
		Result.Location = Contact - PressDirection * StandOffCm - Lateral * FVector::DotProduct(ShoulderOffset, Lateral);
	}
	if (Result.Location.IsNearlyZero())
	{
		Result.Location = Contact - PressDirection * StandOffCm;
	}
	Result.Location.Z = Humanoid->GetActorLocation().Z;
	Result.PushDirection = PressDirection;
	Result.bValid = true;
	return Result;
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::PreparePull(
	AActor* Humanoid, AActor* Target, const FPullInteractionSpec& Spec,
	FVector ApproachLocation, float AcceptanceRadiusCm)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("pull");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->PreparePull(Target, Spec, ApproachLocation, AcceptanceRadiusCm);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::StartPull(
	AActor* Humanoid, AActor* Target, const FPullInteractionSpec& Spec)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("pull");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->StartPull(Target, Spec);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::PrepareCarry(
	AActor* Humanoid, AActor* Target, const FCarryInteractionSpec& Spec,
	FVector ApproachLocation, float AcceptanceRadiusCm)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("carry");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->PrepareCarry(Target, Spec, ApproachLocation, AcceptanceRadiusCm);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::StartCarry(
	AActor* Humanoid, AActor* Target, const FCarryInteractionSpec& Spec)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("carry");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->StartCarry(Target, Spec);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::PrepareKick(
	AActor* Humanoid, AActor* Target, const FKickInteractionSpec& Spec,
	FVector ApproachLocation, float AcceptanceRadiusCm)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("kick");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->PrepareKick(Target, Spec, ApproachLocation, AcceptanceRadiusCm);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::StartKick(
	AActor* Humanoid, AActor* Target, const FKickInteractionSpec& Spec)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("kick");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->StartKick(Target, Spec);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::PrepareBoxing(
	AActor* Humanoid, AActor* Target, const FBoxingInteractionSpec& Spec,
	FVector ApproachLocation, float AcceptanceRadiusCm)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("boxing");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->PrepareBoxing(Target, Spec, ApproachLocation, AcceptanceRadiusCm);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::StartBoxing(
	AActor* Humanoid, AActor* Target, const FBoxingInteractionSpec& Spec)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("boxing");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->StartBoxing(Target, Spec);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::PreparePressButton(
	AActor* Humanoid, AActor* Target, const FPressButtonInteractionSpec& Spec,
	FVector ApproachLocation, float AcceptanceRadiusCm)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("press_button");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->PreparePressButton(Target, Spec, ApproachLocation, AcceptanceRadiusCm);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::StartPressButton(
	AActor* Humanoid, AActor* Target, const FPressButtonInteractionSpec& Spec)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("press_button");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->StartPressButton(Target, Spec);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::StartDoorHandleReach(
	AActor* Humanoid, AActor* Door, const bool bBackSide, const bool bPullDoor,
	const bool bCloseDoor,
	const bool bUseHandle, const float OpenAngleDegrees,
	const FString CrossingAnimationAsset,
	const float CrossingReferenceSpeedCmPerSecond,
	const float CrossingSpeedCmPerSecond,
	const float StanceNormalDistanceCm)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("door");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->StartDoorHandleReach(Door, bBackSide, bPullDoor, bCloseDoor,
		bUseHandle, OpenAngleDegrees, StanceNormalDistanceCm);
	return Component->GetStatus();
}

UHumanoidInteractionComponent* UHumanoidInteractionLibrary::GetOrCreate(AActor* Humanoid)
{
	if (!IsValid(Humanoid)) return nullptr;
	if (UHumanoidInteractionComponent* Existing =
		Humanoid->FindComponentByClass<UHumanoidInteractionComponent>())
	{
		return Existing;
	}
	UHumanoidInteractionComponent* Component =
		NewObject<UHumanoidInteractionComponent>(Humanoid);
	if (!IsValid(Component)) return nullptr;
	Humanoid->AddInstanceComponent(Component);
	Component->RegisterComponent();
	return Component;
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::PreparePush(
	AActor* Humanoid, AActor* Target, const FPushInteractionSpec& Spec,
	FVector ApproachLocation, float AcceptanceRadiusCm)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("push");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->PreparePush(Target, Spec, ApproachLocation, AcceptanceRadiusCm);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::StartPush(
	AActor* Humanoid, AActor* Target, const FPushInteractionSpec& Spec)
{
	UHumanoidInteractionComponent* Component = GetOrCreate(Humanoid);
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Kind = TEXT("push");
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->StartPush(Target, Spec);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::StopInteraction(AActor* Humanoid)
{
	UHumanoidInteractionComponent* Component = IsValid(Humanoid)
		? Humanoid->FindComponentByClass<UHumanoidInteractionComponent>() : nullptr;
	if (!Component)
	{
		FHumanoidInteractionStatus Result;
		Result.State = EHumanoidInteractionState::Failed;
		Result.Error = TEXT("Humanoid has no active interaction component");
		return Result;
	}
	Component->StopInteraction();
	return Component->GetStatus();
}

FHumanoidInteractionStatus UHumanoidInteractionLibrary::GetInteractionStatus(AActor* Humanoid)
{
	const UHumanoidInteractionComponent* Component = IsValid(Humanoid)
		? Humanoid->FindComponentByClass<UHumanoidInteractionComponent>() : nullptr;
	return Component ? Component->GetStatus() : FHumanoidInteractionStatus();
}
