// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "HumanoidInteractionComponent.h"
#include "HumanoidInteractionLibrary.h"
#include "CarryGraspGeometry.h"
#include "HumanoidRig.h"
#include "InteractionPhysicsAssetTools.h"

#include "AnimActionComponent.h"
#include "HumanoidAnimationLibrary.h"
#include "HumanoidInteractionAnimInstance.h"
#include "CarryInteractionAnimInstance.h"
#include "WalkAnywhereTaskActors.h"
#include "HumanoidPathMovement.h"
#include "PullInteractionAnimInstance.h"
#include "PushInteractionAnimInstance.h"
#include "Algo/BinarySearch.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"
#include "Components/PrimitiveComponent.h"
#include "Components/CapsuleComponent.h"
#include "Components/SceneComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Components/SphereComponent.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "PhysicsEngine/PhysicsConstraintComponent.h"
#include "DrawDebugHelpers.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "GameFramework/Controller.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"
#include "AIController.h"
#include "NavigationPath.h"
#include "NavigationSystem.h"
#include "Navigation/PathFollowingComponent.h"

namespace
{
    FName ResolveMeshBone(const USkeletalMeshComponent* Mesh, const FName Role)
    {
        const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
        if (!Asset) return NAME_None;
        return HumanoidRig::ResolveBone(*Asset, Role);
    }

    FVector InteractionClipForward(const USkeletalMesh& Mesh, const UAnimSequence& Sequence)
    {
        return HumanoidRig::ResolveClipForward(Mesh, Sequence, 0.f, Sequence.GetPlayLength() * .1f);
    }

    void AlignInteractionMeshBasis(USkeletalMeshComponent* Mesh, FRotator& RelativeRotation,
        const FString& ClipPath)
    {
        const USkeletalMesh* Asset = Mesh->GetSkeletalMeshAsset();
        const UAnimSequence* Sequence = LoadObject<UAnimSequence>(nullptr, *ClipPath);
        if (!Asset || !Sequence || !Sequence->GetSkeleton()
            || !Sequence->GetSkeleton()->IsCompatibleMesh(Asset, true)) return;
        const FVector Forward = InteractionClipForward(*Asset, *Sequence);
        if (!Forward.IsNearlyZero())
        {
            RelativeRotation.Yaw = -Forward.Rotation().Yaw;
            Mesh->SetRelativeRotation(RelativeRotation);
        }
    }

    TArray<FName> ResolveKnuckles(const USkeletalMeshComponent& Mesh, const bool bLeft)
    {
        TArray<FName> Result;
        if (const USkeletalMesh* Asset = Mesh.GetSkeletalMeshAsset())
        {
            for (const TCHAR* Digit : {TEXT("index1"), TEXT("middle1"), TEXT("ring1"), TEXT("pinky1")})
            {
                const FName Bone = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, Digit));
                if (!Bone.IsNone()) Result.AddUnique(Bone);
            }
        }
        return Result;
    }

    struct FPullRailFrame
    {
        FVector Center, Axis, Extent;
        float Long = 0, Middle = 0;
        bool bSlender = false;
    };
    FPullRailFrame PullRailFrame(const UPrimitiveComponent* Primitive)
    {
        // Query local bounds before rotation, then apply actual component scale.
        // Inverse-transforming the world AABB would retain its empty corners.
        const FBoxSphereBounds Local=Primitive->CalcBounds(FTransform::Identity);
        const FTransform& Transform=Primitive->GetComponentTransform();
        FPullRailFrame R;
        R.Center=Transform.TransformPosition(Local.Origin);
        R.Extent=Local.BoxExtent*Transform.GetScale3D().GetAbs();
        const int32 Axis=R.Extent.Y>=R.Extent.X && R.Extent.Y>=R.Extent.Z ? 1 : (R.Extent.X>=R.Extent.Z ? 0 : 2);
        FVector Unit=FVector::ZeroVector;Unit[Axis]=1;
        R.Axis=Transform.TransformVector(Unit).GetSafeNormal();
        R.Long=R.Extent[Axis];
        R.Middle=R.Extent.X+R.Extent.Y+R.Extent.Z-R.Long-FMath::Min3(R.Extent.X,R.Extent.Y,R.Extent.Z);
        R.bSlender=R.Middle>UE_SMALL_NUMBER && R.Middle<=12.f && R.Long>=R.Middle*3.f;
        return R;
    }

	bool GetSequenceComponentTransformAtTime(const UAnimSequence* Sequence,
		FName Bone, double Time, FTransform& OutTransform)
	{
		return Sequence && HumanoidRig::SampleBoneComponent(*Sequence, Bone, Time, OutTransform);
	}

	bool NeedsCarryLoopBlend(const UAnimSequence* Sequence, const USkeletalMeshComponent& Mesh)
	{
		const USkeletalMesh* Asset = Mesh.GetSkeletalMeshAsset();
		if (!Sequence || !Asset) return false;
		for (const bool bLeft : {true, false})
		{
			const auto Leg = HumanoidRig::ResolveLeg(*Asset, bLeft);
			FTransform Start, End;
			if (Leg.IsValid()
				&& GetSequenceComponentTransformAtTime(Sequence, Leg.Ankle, 0.0, Start)
				&& GetSequenceComponentTransformAtTime(Sequence, Leg.Ankle, Sequence->GetPlayLength(), End))
			{
				// Carry ignores planar root translation, so compare the vertical and
				// angular components of the support foot across the seam.
				if (FMath::Abs(Start.GetLocation().Z - End.GetLocation().Z) > 2.0
					|| Start.GetRotation().AngularDistance(End.GetRotation()) > FMath::DegreesToRadians(8.0))
					return true;
			}
		}
		return false;
	}

}

UHumanoidInteractionComponent::UHumanoidInteractionComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	PrimaryComponentTick.bStartWithTickEnabled = false;
	PrimaryComponentTick.TickGroup = TG_PrePhysics;
}

USkeletalMeshComponent* UHumanoidInteractionComponent::GetMesh() const
{
	return GetOwner() ? GetOwner()->FindComponentByClass<USkeletalMeshComponent>() : nullptr;
}

void UHumanoidInteractionComponent::ResolveInteractionRig()
{
    const USkeletalMeshComponent* Mesh = GetMesh();
    const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
    for (const bool bLeft : {true, false})
    {
        const auto Resolve = [&](const TCHAR* Role)
        {
            return Asset ? HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, Role)) : NAME_None;
        };
        (bLeft ? LeftShoulder : RightShoulder) = Resolve(TEXT("shoulder"));
        (bLeft ? LeftElbow : RightElbow) = Resolve(TEXT("elbow"));
        (bLeft ? LeftWrist : RightWrist) = Resolve(TEXT("wrist"));
        const auto Leg = Asset ? HumanoidRig::ResolveLeg(*Asset, bLeft) : HumanoidRig::FLeg{};
        (bLeft ? LeftFoot : RightFoot) = Leg.IsValid() ? Leg.Foot : Resolve(TEXT("foot"));
        (bLeft ? LeftAnkle : RightAnkle) = Leg.IsValid() ? Leg.Ankle : Resolve(TEXT("ankle"));
        auto& ContactBones = bLeft ? LeftHandContactBones : RightHandContactBones;
        ContactBones.Reset();
        for (const TCHAR* Digit : {TEXT("thumb"), TEXT("index"), TEXT("middle"), TEXT("ring"), TEXT("pinky")})
        {
            for (int32 Joint = 1; Joint <= 3; ++Joint)
            {
                const FString Role = FString(Digit) + FString::FromInt(Joint);
                const FName Bone = Resolve(*Role);
                if (!Bone.IsNone()) ContactBones.AddUnique(Bone);
            }
        }
        const FName Palm = Resolve(TEXT("palm"));
        if (!Palm.IsNone()) ContactBones.AddUnique(Palm);
    }
}

bool UHumanoidInteractionComponent::FPushMotionProfile::IsValid() const
{
	return DurationSeconds > KINDA_SMALL_NUMBER
		&& SampleTimes.Num() >= 2
		&& SampleTimes.Num() == CumulativeTravelCm.Num()
		&& TotalTravelCm > KINDA_SMALL_NUMBER
		&& ReferenceSpeedCmPerSecond > KINDA_SMALL_NUMBER;
}

float UHumanoidInteractionComponent::FPushMotionProfile::DistanceAtTime(
	const float TimeSeconds) const
	{
	if (SampleTimes.Num() < 2 || SampleTimes.Num() != CumulativeTravelCm.Num())
	{
		return 0.0f;
	}
	const float ClampedTime = FMath::Clamp(TimeSeconds, 0.0f, DurationSeconds);
	const int32 UpperIndex = Algo::LowerBound(SampleTimes, ClampedTime);
	if (UpperIndex <= 0)
	{
		return CumulativeTravelCm[0];
	}
	if (UpperIndex >= SampleTimes.Num())
	{
		return CumulativeTravelCm.Last();
	}
	const float TimeA = SampleTimes[UpperIndex - 1];
	const float TimeB = SampleTimes[UpperIndex];
	const float Alpha = TimeB > TimeA
		? (ClampedTime - TimeA) / (TimeB - TimeA) : 0.0f;
	return FMath::Lerp(
		CumulativeTravelCm[UpperIndex - 1], CumulativeTravelCm[UpperIndex], Alpha);
}

float UHumanoidInteractionComponent::FPushMotionProfile::VelocityAtTime(
	const float TimeSeconds) const
	{
	if (SampleTimes.Num() < 2 || SampleTimes.Num() != CumulativeTravelCm.Num())
	{
		return 0.0f;
	}
	const float ClampedTime = FMath::Clamp(TimeSeconds, 0.0f, DurationSeconds);
	const int32 UpperIndex = Algo::LowerBound(SampleTimes, ClampedTime);
	const int32 SegmentIndex = FMath::Clamp(
		UpperIndex <= 0 ? 0 : UpperIndex - 1, 0, SampleTimes.Num() - 2);
	const float SegmentDuration = SampleTimes[SegmentIndex + 1] - SampleTimes[SegmentIndex];
	return SegmentDuration > KINDA_SMALL_NUMBER
		? (CumulativeTravelCm[SegmentIndex + 1] - CumulativeTravelCm[SegmentIndex])
			/ SegmentDuration
		: 0.0f;
}

bool UHumanoidInteractionComponent::BuildPushMotionProfile(
	const UAnimSequence* Sequence, FPushMotionProfile& OutProfile) const
	{
	OutProfile = FPushMotionProfile();
	if (!Sequence || !Sequence->GetSkeleton()
		|| Sequence->GetPlayLength() <= KINDA_SMALL_NUMBER)
	{
		return false;
	}
	const FName Pelvis = ResolveMeshBone(GetMesh(), TEXT("pelvis"));
	if (Pelvis.IsNone()) return false;

	OutProfile.DurationSeconds = Sequence->GetPlayLength();
	const int32 SampleCount = FMath::Clamp(
		FMath::CeilToInt(OutProfile.DurationSeconds * 60.0f), 2, 480);
	TArray<FVector> Locations;
	Locations.Reserve(SampleCount + 1);
	OutProfile.SampleTimes.Reserve(SampleCount + 1);
	OutProfile.CumulativeTravelCm.Reserve(SampleCount + 1);
	for (int32 SampleIndex = 0; SampleIndex <= SampleCount; ++SampleIndex)
	{
		const float Time = OutProfile.DurationSeconds
			* static_cast<float>(SampleIndex) / SampleCount;
		FTransform PelvisPose;
		if (!HumanoidRig::SampleBoneComponent(*Sequence, Pelvis, Time, PelvisPose))
		{
			OutProfile = FPushMotionProfile();
			return false;
		}
		OutProfile.SampleTimes.Add(Time);
		Locations.Add(PelvisPose.GetLocation());
	}
	OutProfile.AuthoredDirection =
		(Locations.Last() - Locations[0]).GetSafeNormal2D();
	if (OutProfile.AuthoredDirection.IsNearlyZero())
	{
		OutProfile = FPushMotionProfile();
		return false;
	}
	OutProfile.CumulativeTravelCm.Add(0.0f);
	for (int32 SampleIndex = 1; SampleIndex <= SampleCount; ++SampleIndex)
	{
		const float SignedForwardDelta = FVector::DotProduct(
			Locations[SampleIndex] - Locations[SampleIndex - 1],
			OutProfile.AuthoredDirection);
		OutProfile.CumulativeTravelCm.Add(
			OutProfile.CumulativeTravelCm.Last() + SignedForwardDelta);
	}
	OutProfile.TotalTravelCm = OutProfile.CumulativeTravelCm.Last();
	OutProfile.ReferenceSpeedCmPerSecond =
		OutProfile.TotalTravelCm / OutProfile.DurationSeconds;
	return OutProfile.IsValid();
}

float UHumanoidInteractionComponent::GetPushAnimationTimeSeconds() const
{
	return InteractionAnimInstance && PushMotionProfile.IsValid()
		? FMath::Clamp(InteractionAnimInstance->GetCurrentTime(),
			0.0f, PushMotionProfile.DurationSeconds)
		: 0.0f;
}

void UHumanoidInteractionComponent::FinishAuthoredPush()
{
	if (bAuthoredPushFinished) return;
	bAuthoredPushFinished = true;
	Status.bAnimationFinished = true;
	Status.RequestedProfileSpeedCmPerSecond = 0.0f;
	Status.AuthoredPhaseSpeedCmPerSecond = 0.0f;
	Status.HumanoidSpeedCmPerSecond = 0.0f;
	if (PushSpec.Mode == EHumanoidInteractionMode::Physical)
	{
		StopInteraction(false);
	}
}

bool UHumanoidInteractionComponent::ConfigurePhysicalMode()
{
	USkeletalMeshComponent* Mesh = GetMesh();
	AActor* Owner = GetOwner();
	if (!Mesh || !Owner)
	{
		return false;
	}
	TInlineComponentArray<UPrimitiveComponent*> Primitives;
	Target->GetComponents(Primitives);
	// Actor location and destination checks must follow the simulated body.
	// Simulating every child of a scene-root actor lets a cabinet's bar and
	// brackets fly away while the actor origin remains stationary.
	UPrimitiveComponent* PhysicsRoot = Cast<UPrimitiveComponent>(
		Target->GetRootComponent());
	if (!PhysicsRoot || Primitives.IsEmpty())
	{
		return false;
	}
	UPhysicsAsset* FineAsset = UInteractionPhysicsAssetTools::ResolveHandCollision(*Mesh, LeftWrist, RightWrist);
	if (!FineAsset)
	{
		UE_LOG(LogTemp, Error, TEXT("Cannot resolve bilateral hand collision: mesh=%s wrists=%s,%s"),
			*GetNameSafe(Mesh->GetSkeletalMeshAsset()), *LeftWrist.ToString(), *RightWrist.ToString());
		return false;
	}
	SavedMeshCollision = Mesh->GetCollisionEnabled();
	SavedMeshResponses = Mesh->GetCollisionResponseToChannels();
	SavedMeshObjectType = Mesh->GetCollisionObjectType();
	SavedMeshPhysicsAsset = Mesh->PhysicsAssetOverride;
	Mesh->SetPhysicsAsset(FineAsset, true);
	Mesh->SetCollisionObjectType(ECC_PhysicsBody);
	Mesh->SetCollisionResponseToAllChannels(ECR_Ignore);
	Mesh->SetCollisionResponseToChannel(ECC_PhysicsBody, ECR_Block);
	Mesh->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
	bMeshCollisionConfigured = true;
	Mesh->SetAllBodiesSimulatePhysics(false);
	if (!Mesh->GetBodyInstance(LeftWrist) || !Mesh->GetBodyInstance(RightWrist))
	{
		ReleasePhysicalContact();
		return false;
	}
	// Animation drives the hand hulls kinematically; Chaos simulates the target.
	// A dynamic arm servo lagged behind the authored hand motion and could not
	// acquire a two-handed pull grip.  The grip below remains a physics joint.
	for (const TObjectPtr<USkeletalBodySetup>& Setup : FineAsset->SkeletalBodySetups)
	{
		if (!Setup) continue;
		if (FBodyInstance* Body = Mesh->GetBodyInstance(Setup->BoneName))
		{
			for (int32 ShapeIndex = 0;
				ShapeIndex < Setup->AggGeom.GetElementCount(); ++ShapeIndex)
			{
				Body->SetShapeCollisionEnabled(ShapeIndex, ECollisionEnabled::NoCollision);
			}
		}
	}
	PhysicalContactStableFrames = 0;
	PhysicalLeftHandTarget = FVector::ZeroVector;
	PhysicalRightHandTarget = FVector::ZeroVector;
	const FBodyInstance* LeftBody = Mesh->GetBodyInstance(LeftWrist);
	UE_LOG(LogTemp, Display,
		TEXT("MeshPhysical configured: asset=%s left_wrist_body=%d simulated=%d collision=%d target=%s"),
		*FineAsset->GetName(), LeftBody != nullptr,
		LeftBody && LeftBody->IsInstanceSimulatingPhysics(),
		LeftBody ? static_cast<int32>(LeftBody->GetShapeCollisionEnabled(0)) : -1,
		*Target->GetName());
	auto CreateHandCollider = [Owner, Mesh](const TCHAR* Name, const FName Bone)
	{
		USphereComponent* Sphere = NewObject<USphereComponent>(Owner, FName(Name));
		if (!Sphere) return static_cast<USphereComponent*>(nullptr);
		Owner->AddInstanceComponent(Sphere);
		Sphere->SetSphereRadius(6.0f);
		Sphere->SetMobility(EComponentMobility::Movable);
		Sphere->SetCollisionObjectType(ECC_WorldDynamic);
		Sphere->SetCollisionResponseToAllChannels(ECR_Ignore);
		// The animated wrists are kinematic and may penetrate a heavy box
		// between ticks. Blocking Chaos contact here produces an unbounded
		// off-centre shove that tips the box before the controlled impulse
		// can respond. Contact is measured against the target's surface trace.
		Sphere->SetCollisionResponseToChannel(ECC_PhysicsBody, ECR_Overlap);
		Sphere->SetCollisionResponseToChannel(ECC_WorldDynamic, ECR_Overlap);
		Sphere->SetCollisionEnabled(ECollisionEnabled::QueryOnly);
		Sphere->RegisterComponent();
		Sphere->AttachToComponent(
			Mesh, FAttachmentTransformRules::SnapToTargetNotIncludingScale, Bone);
		return Sphere;
	};
	LeftHandCollider = CreateHandCollider(TEXT("InteractionLeftHandCollider"), LeftWrist);
	RightHandCollider = CreateHandCollider(TEXT("InteractionRightHandCollider"), RightWrist);
	if (!LeftHandCollider || !RightHandCollider)
	{
		ReleasePhysicalContact();
		return false;
	}
	SavedTargetPhysics.Reset();
	for (UPrimitiveComponent* Primitive : Primitives)
	{
		if (!IsValid(Primitive)) continue;
		FPrimitivePhysicsState& Saved = SavedTargetPhysics.AddDefaulted_GetRef();
		Saved.Primitive = Primitive;
		Saved.CollisionEnabled = Primitive->GetCollisionEnabled();
		Saved.Responses = Primitive->GetCollisionResponseToChannels();
		Saved.ObjectType = Primitive->GetCollisionObjectType();
		Saved.bSimulatePhysics = Primitive->IsSimulatingPhysics();
		Saved.MassKg = Primitive->GetMass();
		Saved.bMassOverride = Primitive->BodyInstance.bOverrideMass;
		Saved.bCanEverAffectNavigation = Primitive->CanEverAffectNavigation();
		Saved.DOFMode = static_cast<uint8>(Primitive->BodyInstance.DOFMode.GetValue());
		Saved.Parent = Primitive->GetAttachParent();
		Saved.Socket = Primitive->GetAttachSocketName();
		Saved.RelativeTransform = Primitive->GetRelativeTransform();
		Primitive->SetMobility(EComponentMobility::Movable);
		// A carried dynamic body remains a collision obstacle for Chaos, but it
		// must not carve the NavMesh underneath the character holding it.
		Primitive->SetCanEverAffectNavigation(false);
		if (Primitive == PhysicsRoot)
		{
			Primitive->SetCollisionObjectType(ECC_PhysicsBody);
			Primitive->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
			Primitive->SetCollisionResponseToChannel(ECC_PhysicsBody, ECR_Block);
			Primitive->SetCollisionResponseToChannel(ECC_WorldDynamic, ECR_Block);
			// The capsule is a navigation proxy; the mesh-derived physics bodies
			// provide the actual contact with the dynamic target.
			Primitive->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore);
			Primitive->SetSimulatePhysics(true);
			if (bPullInteraction)
			{
				// A ground-supported sliding load must not follow the
				// animation's vertical wrist motion off the floor.
				Primitive->SetConstraintMode(EDOFMode::XYPlane);
			}
			const float PhysicalMassKg = bCarryInteraction
				? CarrySpec.PhysicalMassKg : PushSpec.PhysicalMassKg;
			if (PhysicalMassKg > 0.0f)
			{
				Primitive->SetMassOverrideInKg(NAME_None, PhysicalMassKg, true);
			}
		}
		else
		{
			// Decorative children follow the simulated root and retain physical
			// collision so the pull bar has geometry beyond visual decoration.
			Primitive->SetSimulatePhysics(false);
			Primitive->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
		}
	}
	for (FPrimitivePhysicsState& Saved : SavedTargetPhysics)
	{
		UPrimitiveComponent* Primitive = Saved.Primitive.Get();
		if (Primitive && Primitive != PhysicsRoot)
		{
			Primitive->WeldTo(PhysicsRoot);
			Saved.bWeldedForInteraction = true;
		}
	}
	if (SavedTargetPhysics.IsEmpty())
	{
		ReleasePhysicalContact();
		return false;
	}
	UE_LOG(LogTemp, Display,
		TEXT("MeshPhysical target: mass=%.2fkg location=%s velocity=%s"),
		PhysicsRoot->GetMass(), *Target->GetActorLocation().ToString(),
		*PhysicsRoot->GetPhysicsLinearVelocity().ToString());
	// Component collision cannot participate in Chaos while its owning actor has
	// collision disabled. Search-authored props deliberately start this way so
	// they do not affect approach navigation; physical interaction owns and
	// restores the actor-level flag for the duration of the grasp.
	bSavedTargetActorCollisionEnabled = Target->GetActorEnableCollision();
	bTargetActorCollisionConfigured = true;
	Target->SetActorEnableCollision(true);
	bModeActivated = true;
	return true;
}

bool UHumanoidInteractionComponent::AttachAnimationTarget()
{
	USkeletalMeshComponent* Mesh = GetMesh();
	USceneComponent* Root = IsValid(Target) ? Target->GetRootComponent() : nullptr;
	if (!Mesh || !Root || (!PushSpec.AttachmentBone.IsNone()
		&& Mesh->GetBoneIndex(PushSpec.AttachmentBone) == INDEX_NONE))
	{
		return false;
	}
	SavedTargetParent = Root->GetAttachParent();
	SavedTargetSocket = Root->GetAttachSocketName();
	if (!Target->AttachToComponent(
		Mesh, FAttachmentTransformRules::KeepWorldTransform, PushSpec.AttachmentBone))
	{
		SavedTargetParent.Reset();
		SavedTargetSocket = NAME_None;
		return false;
	}
	bModeActivated = true;
	Status.bTargetAttached = true;
	return true;
}

void UHumanoidInteractionComponent::ReleasePhysicalContact()
{
	if (LeftGripConstraint) LeftGripConstraint->DestroyComponent();
	if (RightGripConstraint) RightGripConstraint->DestroyComponent();
	LeftGripConstraint = nullptr;
	RightGripConstraint = nullptr;
	Status.bPhysicalGripActive = false;
	Status.PhysicalGripForceNewtons = 0.0f;
	Status.PhysicalGripGuideErrorCm = 0.0f;
	if (bMeshCollisionConfigured)
	{
		if (USkeletalMeshComponent* Mesh = GetMesh())
		{
			Mesh->SetPhysicsAsset(SavedMeshPhysicsAsset.Get(), true);
			Mesh->SetCollisionObjectType(SavedMeshObjectType);
			Mesh->SetCollisionEnabled(SavedMeshCollision);
			Mesh->SetCollisionResponseToChannels(SavedMeshResponses);
		}
	}
	bMeshCollisionConfigured = false;
	PhysicalContactStableFrames = 0;
	PhysicalLeftHandTarget = FVector::ZeroVector;
	PhysicalRightHandTarget = FVector::ZeroVector;
	SavedMeshPhysicsAsset = nullptr;
	if (LeftHandCollider) LeftHandCollider->DestroyComponent();
	if (RightHandCollider) RightHandCollider->DestroyComponent();
	LeftHandCollider = nullptr;
	RightHandCollider = nullptr;
}

bool UHumanoidInteractionComponent::ConstrainPhysicalPullGrip(
	const FVector& LeftPoint, const FVector& RightPoint)
{
	if (LeftGripConstraint && RightGripConstraint) return true;
	USkeletalMeshComponent* Mesh = GetMesh();
	UPrimitiveComponent* Body = IsValid(Target)
		? Cast<UPrimitiveComponent>(Target->GetRootComponent()) : nullptr;
	AActor* Owner = GetOwner();
	if (!Mesh || !Body || !Owner || !Body->IsSimulatingPhysics()) return false;
	auto CreateGrip = [Owner, Mesh, Body](const FName Name, const FName Bone,
		const FVector& Point)
	{
		UPhysicsConstraintComponent* Constraint =
			NewObject<UPhysicsConstraintComponent>(Owner, Name);
		if (!Constraint) return static_cast<UPhysicsConstraintComponent*>(nullptr);
		Owner->AddInstanceComponent(Constraint);
		Constraint->SetWorldLocation(Point);
		Constraint->SetLinearXLimit(LCM_Locked, 0.0f);
		Constraint->SetLinearYLimit(LCM_Locked, 0.0f);
		Constraint->SetLinearZLimit(LCM_Locked, 0.0f);
		Constraint->SetAngularSwing1Limit(ACM_Free, 0.0f);
		Constraint->SetAngularSwing2Limit(ACM_Free, 0.0f);
		Constraint->SetAngularTwistLimit(ACM_Free, 0.0f);
		// The grip joint supplies a sustained pulling force, while the hand
		// convex hulls must still resolve contact against the target mesh.
		Constraint->SetDisableCollision(false);
		Constraint->RegisterComponent();
		Constraint->SetConstrainedComponents(Mesh, Bone, Body, NAME_None);
		return Constraint;
	};
	LeftGripConstraint = CreateGrip(TEXT("InteractionLeftGripConstraint"),
		LeftWrist, LeftPoint);
	RightGripConstraint = CreateGrip(TEXT("InteractionRightGripConstraint"),
		RightWrist, RightPoint);
	if (LeftGripConstraint && RightGripConstraint)
	{
		UE_LOG(LogTemp, Display,
			TEXT("MeshPhysical pull grip created: left=%s right=%s target=%s"),
			*LeftPoint.ToString(), *RightPoint.ToString(),
			*Target->GetActorLocation().ToString());
		return true;
	}
	if (LeftGripConstraint) LeftGripConstraint->DestroyComponent();
	if (RightGripConstraint) RightGripConstraint->DestroyComponent();
	LeftGripConstraint = nullptr;
	RightGripConstraint = nullptr;
	return false;
}

bool UHumanoidInteractionComponent::ConstrainPhysicalCarryGrip(
	const FVector& LeftPoint, const FVector& RightPoint)
{
	if (LeftGripConstraint && RightGripConstraint) return true;
	USkeletalMeshComponent* Mesh = GetMesh();
	UPrimitiveComponent* Body = IsValid(Target)
		? Cast<UPrimitiveComponent>(Target->GetRootComponent()) : nullptr;
	AActor* Owner = GetOwner();
	if (!Mesh || !Body || !Owner || !Body->IsSimulatingPhysics()) return false;

	// Each wrist owns one compliant, force-limited point joint. The small soft
	// travel absorbs animation/physics disagreement, while the native Chaos
	// break threshold gives an overloaded prop a real release path.
	auto CreateGrip = [this, Owner, Mesh, Body](const FName Name, const FName Bone,
		const FVector& Point)
	{
		UPhysicsConstraintComponent* Constraint =
			NewObject<UPhysicsConstraintComponent>(Owner, Name);
		if (!Constraint) return static_cast<UPhysicsConstraintComponent*>(nullptr);
		Owner->AddInstanceComponent(Constraint);
		Constraint->SetWorldLocation(Point);
		Constraint->SetLinearXLimit(LCM_Limited,
			CarrySpec.PhysicalGripLinearLimitCm);
		Constraint->SetLinearYLimit(LCM_Limited,
			CarrySpec.PhysicalGripLinearLimitCm);
		Constraint->SetLinearZLimit(LCM_Limited,
			CarrySpec.PhysicalGripLinearLimitCm);
		Constraint->ConstraintInstance.SetSoftLinearLimitParams(
			true, CarrySpec.PhysicalGripStiffness,
			CarrySpec.PhysicalGripDamping, 0.0f, 0.0f);
		Constraint->SetLinearPositionDrive(true, true, true);
		Constraint->SetLinearVelocityDrive(true, true, true);
		Constraint->SetLinearPositionTarget(FVector::ZeroVector);
		Constraint->SetLinearVelocityTarget(FVector::ZeroVector);
		Constraint->SetLinearDriveAccelerationMode(true);
		Constraint->SetLinearDriveParams(
			CarrySpec.PhysicalGripStiffness,
			CarrySpec.PhysicalGripDamping,
			CarrySpec.PhysicalGripMaxForceNewtons * 100.0f);
		Constraint->SetLinearBreakable(true,
			CarrySpec.PhysicalGripBreakForceNewtons * 100.0f);
		Constraint->SetAngularSwing1Limit(ACM_Free, 0.0f);
		Constraint->SetAngularSwing2Limit(ACM_Free, 0.0f);
		Constraint->SetAngularTwistLimit(ACM_Free, 0.0f);
		// Projection injects a post-solve correction (and can teleport at large
		// error), which would bypass both compliance and a meaningful load limit.
		Constraint->SetProjectionEnabled(false);
		// Constraint contact is authoritative during carry. Disabling collision
		// for the constrained pair prevents the kinematic wrist hull from adding
		// a second, explosive response to the same grip.
		Constraint->SetDisableCollision(true);
		Constraint->RegisterComponent();
		Constraint->SetConstrainedComponents(Mesh, Bone, Body, NAME_None);
		return Constraint;
	};
	LeftGripConstraint = CreateGrip(TEXT("CarryLeftGripConstraint"),
		LeftWrist, LeftPoint);
	RightGripConstraint = CreateGrip(TEXT("CarryRightGripConstraint"),
		RightWrist, RightPoint);
	if (LeftGripConstraint && RightGripConstraint)
	{
		Status.bPhysicalGripActive = true;
		Status.bPhysicalGripBroken = false;
		Status.PhysicalGripForceNewtons = 0.0f;
		Status.PhysicalGripGuideErrorCm = 0.0f;
		UE_LOG(LogTemp, Display,
			TEXT("[SimInteraction] compliant carry grip created: left=%s right=%s mass=%.2fkg limit=%.1fcm max=%.0fN break=%.0fN"),
			*LeftPoint.ToString(), *RightPoint.ToString(), Body->GetMass(),
			CarrySpec.PhysicalGripLinearLimitCm,
			CarrySpec.PhysicalGripMaxForceNewtons,
			CarrySpec.PhysicalGripBreakForceNewtons);
		return true;
	}
	if (LeftGripConstraint) LeftGripConstraint->DestroyComponent();
	if (RightGripConstraint) RightGripConstraint->DestroyComponent();
	LeftGripConstraint = nullptr;
	RightGripConstraint = nullptr;
	return false;
}

void UHumanoidInteractionComponent::RestoreInteractionMode()
{
	if (!bModeActivated) return;
	// Carry saves primitive physics state and attaches the object. Detach first;
	// restoring physics alone would otherwise leave the dropped object parented
	// to the humanoid mesh.
	if (Status.bTargetAttached && IsValid(Target))
	{
		Target->DetachFromActor(FDetachmentTransformRules::KeepWorldTransform);
		if (USceneComponent* Parent = SavedTargetParent.Get())
		{
			Target->AttachToComponent(
				Parent, FAttachmentTransformRules::KeepWorldTransform, SavedTargetSocket);
		}
	}
	if (!SavedTargetPhysics.IsEmpty())
	{
		ReleasePhysicalContact();
		for (const FPrimitivePhysicsState& Saved : SavedTargetPhysics)
		{
			if (!Saved.bWeldedForInteraction) continue;
			if (UPrimitiveComponent* Primitive = Saved.Primitive.Get())
			{
				Primitive->UnWeldFromParent();
				if (USceneComponent* Parent = Saved.Parent.Get())
				{
					Primitive->AttachToComponent(Parent,
						FAttachmentTransformRules::KeepWorldTransform, Saved.Socket);
					Primitive->SetRelativeTransform(Saved.RelativeTransform);
				}
			}
		}
		for (const FPrimitivePhysicsState& Saved : SavedTargetPhysics)
		{
			if (UPrimitiveComponent* Primitive = Saved.Primitive.Get())
			{
				Primitive->SetSimulatePhysics(Saved.bSimulatePhysics);
				Primitive->SetConstraintMode(
					static_cast<EDOFMode::Type>(Saved.DOFMode));
				Primitive->SetMassOverrideInKg(
					NAME_None, Saved.MassKg, Saved.bMassOverride);
				Primitive->SetCollisionEnabled(Saved.CollisionEnabled);
				Primitive->SetCollisionObjectType(Saved.ObjectType);
				Primitive->SetCollisionResponseToChannels(Saved.Responses);
				Primitive->SetCanEverAffectNavigation(
					Saved.bCanEverAffectNavigation);
			}
		}
		SavedTargetPhysics.Reset();
		Status.bTargetSimulatingPhysics = false;
		Status.TargetSpeedCmPerSecond = 0.0f;
	}
	else if (!Status.bTargetAttached && IsValid(Target))
	{
		Target->DetachFromActor(FDetachmentTransformRules::KeepWorldTransform);
		if (USceneComponent* Parent = SavedTargetParent.Get())
		{
			Target->AttachToComponent(
				Parent, FAttachmentTransformRules::KeepWorldTransform, SavedTargetSocket);
		}
	}
	Status.bTargetAttached = false;
	if (bTargetActorCollisionConfigured && IsValid(Target))
	{
		Target->SetActorEnableCollision(bSavedTargetActorCollisionEnabled);
	}
	bTargetActorCollisionConfigured = false;
	SavedTargetParent.Reset();
	SavedTargetSocket = NAME_None;
	bModeActivated = false;
}

void UHumanoidInteractionComponent::UpdateTargetRuntimeStatus()
{
	Status.bTargetAttached = IsValid(Target)
		&& Target->GetRootComponent()
		&& Target->GetRootComponent()->GetAttachParent() != nullptr;
	Status.bTargetSimulatingPhysics = false;
	Status.TargetSpeedCmPerSecond = 0.0f;
	for (const FPrimitivePhysicsState& Saved : SavedTargetPhysics)
	{
		if (const UPrimitiveComponent* Primitive = Saved.Primitive.Get())
		{
			Status.bTargetSimulatingPhysics |= Primitive->IsSimulatingPhysics();
			Status.TargetSpeedCmPerSecond = FMath::Max(
				Status.TargetSpeedCmPerSecond,
				Primitive->GetPhysicsLinearVelocity().Size());
		}
	}
}

bool UHumanoidInteractionComponent::UpdateDestinationStatus()
{
	if (!PushSpec.bUseDestination || !IsValid(Target))
	{
		Status.bDestinationReached = false;
		Status.DestinationRemainingDistanceCm = 0.0f;
		return false;
	}
	Status.bUseDestination = true;
	Status.Destination = PushSpec.Destination;
	Status.DestinationRemainingDistanceCm = FVector::Dist2D(
		Target->GetActorLocation(), PushSpec.Destination);
	Status.bDestinationReached = Status.DestinationRemainingDistanceCm
		<= PushSpec.DestinationToleranceCm;
	return Status.bDestinationReached;
}

bool UHumanoidInteractionComponent::ValidateArm(
	const FName Shoulder, const FName Elbow, const FName Wrist, FString& OutError) const
{
	const USkeletalMeshComponent* Mesh = GetMesh();
	for (const FName Bone : {Shoulder, Elbow, Wrist})
	{
		if (!Mesh || Mesh->GetBoneIndex(Bone) == INDEX_NONE)
		{
			OutError = FString::Printf(TEXT("Humanoid skeleton has no required push IK bone '%s'"), *Bone.ToString());
			return false;
		}
	}
	return true;
}

void UHumanoidInteractionComponent::Fail(const FString& Error)
{
	RestoreApproachTargetPawnCollision();
	if (bCarryInteraction && Status.State == EHumanoidInteractionState::Approaching)
	{
		if (APawn* Pawn = Cast<APawn>(GetOwner()))
			if (AController* Controller = Pawn->GetController()) Controller->StopMovement();
	}
	if (bCarryNavigationMoveRequested) StopCarryGlobalMove();
	EndDoorBodyFollow();
	if (ACharacter* Character = Cast<ACharacter>(GetOwner()))
	{
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			PrimaryComponentTick.RemovePrerequisite(
				Movement, Movement->PrimaryComponentTick);
		}
	}
	// A carry failure can happen after the target has been attached and its
	// collision/physics state has been changed.  Always return ownership and
	// restore those exact settings before disabling the interaction tick.
	if ((bCarryInteraction || bKickInteraction || bBoxingInteraction) && bModeActivated)
	{
		RestoreInteractionMode();
	}
	if (bPressButtonInteraction)
	{
		if (AWalkAnywhereButton* Button = Cast<AWalkAnywhereButton>(Target))
		{
			Button->SetPressAlpha(0.0f);
		}
	}
	if (InteractionAnimInstance)
	{
		InteractionAnimInstance->ClearInteractionTargets();
		InteractionAnimInstance->ClearKickFootTarget();
		InteractionAnimInstance->StopAnim();
	}
	if (USkeletalMeshComponent* Mesh = GetMesh())
	{
		Mesh->PrimaryComponentTick.RemovePrerequisite(this, PrimaryComponentTick);
	}
	if (bForcedPoseTick)
	{
		if (USkeletalMeshComponent* Mesh = GetMesh())
		{
			Mesh->VisibilityBasedAnimTickOption =
				static_cast<EVisibilityBasedAnimTickOption>(SavedVisibilityBasedAnimTickOption);
		}
		bForcedPoseTick = false;
	}
	Status.State = EHumanoidInteractionState::Failed;
	Status.Error = Error;
	SetComponentTickEnabled(false);
	UE_LOG(LogTemp, Error, TEXT("[SimInteraction] %s"), *Error);
}

bool UHumanoidInteractionComponent::PreparePush(
	AActor* InTarget, const FPushInteractionSpec& InSpec,
	const FVector& InApproachLocation, const float InAcceptanceRadiusCm)
{
	return PrepareLinearInteraction(
		InTarget, InSpec, InApproachLocation, InAcceptanceRadiusCm, false);
}

bool UHumanoidInteractionComponent::PreparePull(
	AActor* InTarget, const FPullInteractionSpec& InSpec,
	const FVector& InApproachLocation, const float InAcceptanceRadiusCm)
{
	return PrepareLinearInteraction(
		InTarget, InSpec, InApproachLocation, InAcceptanceRadiusCm, true);
}

bool UHumanoidInteractionComponent::PrepareCarry(
	AActor* InTarget, const FCarryInteractionSpec& InSpec,
	const FVector& InApproachLocation, const float InAcceptanceRadiusCm)
{
	StopInteraction(false);
	Status = FHumanoidInteractionStatus();
	Status.Kind = TEXT("carry");
	Status.Phase = TEXT("approach");
	Status.Mode = InSpec.Mode;
	if (!IsValid(InTarget) || InTarget == GetOwner())
	{
		Fail(TEXT("Carry target must be a valid actor distinct from the humanoid"));
		return false;
	}
	if (InAcceptanceRadiusCm < 0.0f)
	{
		Fail(TEXT("Carry approach acceptance radius cannot be negative"));
		return false;
	}
	Target = InTarget;
	CarrySpec = InSpec;
	CarryApproachNoProgressSeconds = 0.0f;
	CarryApproachLastDistance = TNumericLimits<float>::Max();
	CarryApproachProgressLocation = FVector(TNumericLimits<float>::Max());
	CarryContactLossSeconds = 0.0f;
	bCarrySurfaceContactsValid = false;
	bCarryInteraction = true;
	bPullInteraction = false;
	bModeActivated = false;
	ApproachLocation = InApproachLocation;
	ApproachAcceptanceRadiusCm = InAcceptanceRadiusCm;
	Status.TargetName = InTarget->GetName();
	Status.bUseDestination = InSpec.bUseDestination;
	Status.Destination = InSpec.Destination;
	Status.DestinationRemainingDistanceCm = InSpec.bUseDestination
		? FVector::Dist2D(InTarget->GetActorLocation(), InSpec.Destination) : 0.0f;
	Status.State = EHumanoidInteractionState::Approaching;
	Status.Error.Reset();
	SetComponentTickEnabled(true);
	return true;
}

bool UHumanoidInteractionComponent::PrepareLinearInteraction(
	AActor* InTarget, const FPushInteractionSpec& InSpec,
	const FVector& InApproachLocation, const float InAcceptanceRadiusCm,
	const bool bInPull)
{
	StopInteraction(false);
	Status = FHumanoidInteractionStatus();
	Status.Kind = bInPull ? TEXT("pull") : TEXT("push");
	Status.Mode = InSpec.Mode;
	if (!IsValid(InTarget) || InTarget == GetOwner())
	{
		Fail(TEXT("Push target must be a valid actor distinct from the humanoid"));
		return false;
	}
	FVector Direction = InSpec.bUseDestination
		? InSpec.Destination - InTarget->GetActorLocation()
		: InSpec.PushDirection;
	Direction.Z = 0.0f;
	if (!Direction.Normalize() || InAcceptanceRadiusCm < 0.0f)
	{
		Fail(TEXT("Push approach has an invalid direction or acceptance radius"));
		return false;
	}
	Target = InTarget;
	PushSpec = InSpec;
	IgnoreApproachTargetPawnCollision();
	PushSpec.PushDirection = Direction;
	bPullInteraction = bInPull;
	bInteractionContactReady = false;
	bLeftPullGripAnchored = false;
	bRightPullGripAnchored = false;
	Status.bUseDestination = InSpec.bUseDestination;
	Status.Destination = InSpec.Destination;
	Status.DestinationRemainingDistanceCm = InSpec.bUseDestination
		? FVector::Dist2D(InTarget->GetActorLocation(), InSpec.Destination) : 0.0f;
	ApproachLocation = InApproachLocation;
	ApproachAcceptanceRadiusCm = InAcceptanceRadiusCm;
    PullApproachNoProgressSeconds=0.f;
    PullApproachProgressLocation=GetOwner()->GetActorLocation();
	Status.TargetName = InTarget->GetName();
	Status.State = EHumanoidInteractionState::Approaching;
	Status.Error.Reset();
	SetComponentTickEnabled(true);
	return true;
}

bool UHumanoidInteractionComponent::StartPush(
	AActor* InTarget, const FPushInteractionSpec& InSpec)
{
	return StartLinearInteraction(InTarget, InSpec, false);
}

bool UHumanoidInteractionComponent::StartPull(
	AActor* InTarget, const FPullInteractionSpec& InSpec)
{
	return StartLinearInteraction(InTarget, InSpec, true);
}

bool UHumanoidInteractionComponent::StartCarry(
	AActor* InTarget, const FCarryInteractionSpec& InSpec)
{
	return StartCarryInternal(InTarget, InSpec);
}

bool UHumanoidInteractionComponent::PrepareKick(
	AActor* InTarget, const FKickInteractionSpec& InSpec,
	const FVector& InApproachLocation, const float InAcceptanceRadiusCm)
{
	StopInteraction(false);
	Status = FHumanoidInteractionStatus();
	Status.Kind = TEXT("kick");
	Status.Phase = TEXT("approach");
	Status.Mode = EHumanoidInteractionMode::Physical;
	if (!IsValid(InTarget) || InTarget == GetOwner())
	{
		Fail(TEXT("Kick target must be a valid actor distinct from the humanoid"));
		return false;
	}
	if (!FMath::IsFinite(InAcceptanceRadiusCm) || InAcceptanceRadiusCm < 0.0f)
	{
		Fail(TEXT("Kick approach acceptance radius cannot be negative"));
		return false;
	}
	Target = InTarget;
	KickSpec = InSpec;
	bKickInteraction = true;
	bCarryInteraction = false;
	bPullInteraction = false;
	bDoorHandleReach = false;
	bModeActivated = false;
	ApproachLocation = InApproachLocation;
	ApproachAcceptanceRadiusCm = InAcceptanceRadiusCm;
	Status.TargetName = InTarget->GetName();
	Status.State = EHumanoidInteractionState::Approaching;
	Status.Error.Reset();
	SetComponentTickEnabled(true);
	return true;
}

bool UHumanoidInteractionComponent::StartKick(
	AActor* InTarget, const FKickInteractionSpec& InSpec)
{
	return StartKickInternal(InTarget, InSpec);
}

bool UHumanoidInteractionComponent::ConfigureKickPhysics()
{
	if (!IsValid(Target)) return false;
	TInlineComponentArray<UPrimitiveComponent*> Primitives;
	Target->GetComponents(Primitives);
	UPrimitiveComponent* PhysicsRoot = Cast<UPrimitiveComponent>(Target->GetRootComponent());
	if (!PhysicsRoot || Primitives.IsEmpty()) return false;

	SavedTargetPhysics.Reset();
	for (UPrimitiveComponent* Primitive : Primitives)
	{
		if (!IsValid(Primitive)) continue;
		FPrimitivePhysicsState& Saved = SavedTargetPhysics.AddDefaulted_GetRef();
		Saved.Primitive = Primitive;
		Saved.CollisionEnabled = Primitive->GetCollisionEnabled();
		Saved.Responses = Primitive->GetCollisionResponseToChannels();
		Saved.ObjectType = Primitive->GetCollisionObjectType();
		Saved.bSimulatePhysics = Primitive->IsSimulatingPhysics();
		Saved.MassKg = Primitive->GetMass();
		Saved.bMassOverride = Primitive->BodyInstance.bOverrideMass;
		Saved.bCanEverAffectNavigation = Primitive->CanEverAffectNavigation();
		Saved.DOFMode = static_cast<uint8>(Primitive->BodyInstance.DOFMode.GetValue());
		Saved.Parent = Primitive->GetAttachParent();
		Saved.Socket = Primitive->GetAttachSocketName();
		Saved.RelativeTransform = Primitive->GetRelativeTransform();
		Primitive->SetMobility(EComponentMobility::Movable);
		Primitive->SetCanEverAffectNavigation(false);
		if (Primitive == PhysicsRoot)
		{
			Primitive->SetCollisionObjectType(ECC_PhysicsBody);
			Primitive->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
			Primitive->SetCollisionResponseToChannel(ECC_WorldStatic, ECR_Block);
			Primitive->SetCollisionResponseToChannel(ECC_WorldDynamic, ECR_Block);
			Primitive->SetCollisionResponseToChannel(ECC_PhysicsBody, ECR_Block);
			Primitive->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore);
			Primitive->SetSimulatePhysics(true);
			if (KickSpec.PhysicalMassKg > KINDA_SMALL_NUMBER)
			{
				Primitive->SetMassOverrideInKg(
					NAME_None, KickSpec.PhysicalMassKg, true);
			}
		}
		else
		{
			Primitive->SetSimulatePhysics(false);
			Primitive->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
		}
	}
	for (FPrimitivePhysicsState& Saved : SavedTargetPhysics)
	{
		UPrimitiveComponent* Primitive = Saved.Primitive.Get();
		if (Primitive && Primitive != PhysicsRoot)
		{
			Primitive->WeldTo(PhysicsRoot);
			Saved.bWeldedForInteraction = true;
		}
	}
	if (SavedTargetPhysics.IsEmpty()) return false;
	bSavedTargetActorCollisionEnabled = Target->GetActorEnableCollision();
	bTargetActorCollisionConfigured = true;
	Target->SetActorEnableCollision(true);
	KickPhysicsRoot = PhysicsRoot;
	bModeActivated = true;
	return true;
}

bool UHumanoidInteractionComponent::StartKickInternal(
	AActor* InTarget, const FKickInteractionSpec& InSpec)
{
	Status = FHumanoidInteractionStatus();
	Status.Kind = TEXT("kick");
	Status.Phase = TEXT("windup");
	Status.Mode = EHumanoidInteractionMode::Physical;
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	if (!IsValid(InTarget) || InTarget == Owner || !Owner || !Asset)
	{
		Fail(TEXT("Kick requires a valid target and humanoid skeletal mesh"));
		return false;
	}
	const auto StrikeLeg = HumanoidRig::ResolveLeg(*Asset, !InSpec.bRightFoot);
	const auto SupportLeg = HumanoidRig::ResolveLeg(*Asset, InSpec.bRightFoot);
	if (!StrikeLeg.IsValid() || !SupportLeg.IsValid())
	{
		Fail(TEXT("Kick requires a bound hip, knee and ankle chain for each leg"));
		return false;
	}
	if (InSpec.AnimationAsset.IsEmpty()
		|| !FMath::IsFinite(InSpec.StandOffCm) || InSpec.StandOffCm <= 0.0f
		|| !FMath::IsFinite(InSpec.FootSurfaceOffsetCm) || InSpec.FootSurfaceOffsetCm < 0.0f
		|| !FMath::IsFinite(InSpec.WindupDistanceCm) || InSpec.WindupDistanceCm < 0.0f
		|| !FMath::IsFinite(InSpec.WindupLiftCm) || InSpec.WindupLiftCm < 0.0f
		|| !FMath::IsFinite(InSpec.WindupSeconds) || InSpec.WindupSeconds <= 0.0f
		|| !FMath::IsFinite(InSpec.StrikeSeconds) || InSpec.StrikeSeconds <= 0.0f
		|| !FMath::IsFinite(InSpec.RecoverSeconds) || InSpec.RecoverSeconds <= 0.0f
		|| !FMath::IsFinite(InSpec.ImpulseKgCmPerSecond)
		|| InSpec.ImpulseKgCmPerSecond <= 0.0f
		|| !FMath::IsFinite(InSpec.PhysicalMassKg) || InSpec.PhysicalMassKg < 0.0f)
	{
		Fail(TEXT("Kick specification has invalid animation, distance, timing, mass, or impulse values"));
		return false;
	}
	const FBox Bounds = InTarget->GetComponentsBoundingBox(true);
	if (!Bounds.IsValid)
	{
		Fail(TEXT("Kick target has no valid component bounds"));
		return false;
	}

	if (ACharacter* Character = Cast<ACharacter>(Owner))
	{
		if (AController* Controller = Character->GetController()) Controller->StopMovement();
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			Movement->StopMovementImmediately();
			Movement->bOrientRotationToMovement = false;
		}
	}
	FVector Direction = Bounds.GetCenter() - Owner->GetActorLocation();
	Direction.Z = 0.0f;
	if (!Direction.Normalize()) Direction = Owner->GetActorForwardVector().GetSafeNormal2D();
	if (Direction.IsNearlyZero()) Direction = FVector::ForwardVector;
	if (InSpec.bFaceTarget)
	{
		FRotator Facing = Owner->GetActorRotation();
		Facing.Yaw = Direction.Rotation().Yaw;
		Owner->SetActorRotation(Facing);
	}

	Target = InTarget;
	KickSpec = InSpec;
	PushSpec.Mode = EHumanoidInteractionMode::Physical;
	PushSpec.PhysicalMassKg = InSpec.PhysicalMassKg;
	bKickInteraction = true;
	bCarryInteraction = false;
	bPullInteraction = false;
	bDoorHandleReach = false;
	bModeActivated = false;
	KickPhase = EKickPhase::Windup;
	KickPhaseElapsedSeconds = 0.0f;
	bKickImpulseApplied = false;
	KickDirectionWorld = Direction;
	KickStartActorLocation = Owner->GetActorLocation();
	KickInitialTargetLocation = InTarget->GetActorLocation();
	KickStartFootWorld = Mesh->GetBoneLocation(StrikeLeg.Ankle, EBoneSpaces::WorldSpace);
	KickStartSupportFootWorld = Mesh->GetBoneLocation(
		SupportLeg.Ankle, EBoneSpaces::WorldSpace);
	KickSupportKneePoleWorld = Mesh->GetBoneLocation(
		SupportLeg.Knee, EBoneSpaces::WorldSpace);
	const FVector Extent = Bounds.GetExtent();
	const float DirectionalExtent = FMath::Abs(Direction.X) * Extent.X
		+ FMath::Abs(Direction.Y) * Extent.Y;
	KickContactPointWorld = Bounds.GetCenter() - Direction * DirectionalExtent;
	const float AutoHeight = FMath::Min(30.0f, 0.45f * (2.0f * Extent.Z));
	KickContactPointWorld.Z = Bounds.Min.Z + FMath::Clamp(
		InSpec.ContactHeightCm >= 0.0f ? InSpec.ContactHeightCm : AutoHeight,
		2.0f, FMath::Max(2.0f, 2.0f * Extent.Z - 2.0f));
	KickContactFootWorld = KickContactPointWorld
		- Direction * InSpec.FootSurfaceOffsetCm;
	KickWindupFootWorld = KickStartFootWorld
		- Direction * InSpec.WindupDistanceCm
		+ FVector::UpVector * InSpec.WindupLiftCm;

	Status.TargetName = InTarget->GetName();
	Status.State = EHumanoidInteractionState::Active;
	Status.KickFootTargetWorld = KickStartFootWorld;
	Status.KickTargetDisplacementCm = 0.0f;
	Status.KickActorDriftCm = 0.0f;
	Status.bKickImpulseApplied = false;
	SavedVisibilityBasedAnimTickOption = static_cast<uint8>(Mesh->VisibilityBasedAnimTickOption);
	bForcedPoseTick = true;
	Mesh->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
	InitialMeshRelativeLocation = Mesh->GetRelativeLocation();
	InitialMeshRelativeRotation = Mesh->GetRelativeRotation();
	AlignInteractionMeshBasis(Mesh, InitialMeshRelativeRotation, InSpec.AnimationAsset);
	FPoseSnapshot EntryPoseSnapshot;
	Mesh->SnapshotPose(EntryPoseSnapshot);
	Mesh->SetAnimationMode(EAnimationMode::AnimationBlueprint);
	Mesh->SetAnimInstanceClass(UCarryInteractionAnimInstance::StaticClass());
	InteractionAnimInstance = Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance());
	if (!InteractionAnimInstance || !LoadCarryAnimation(InSpec.AnimationAsset, true))
	{
		Fail(FString::Printf(TEXT("Kick animation is missing or incompatible: %s"),
			*InSpec.AnimationAsset));
		return false;
	}
	InteractionAnimInstance->SetInteractionHandMask(false, false);
	InteractionAnimInstance->ClearInteractionTargets();
	InteractionAnimInstance->SetConstrainRealBoneLengths(true);
	InteractionAnimInstance->RequestPoseBlendFromSnapshot(EntryPoseSnapshot, 0.20f);
	// Prime the new single-node proxy before its first rendered frame. Without
	// this zero-time update, the proxy briefly evaluates the asset/reference
	// pose before it has consumed EntryPoseSnapshot, collapsing both feet well
	// below the floor for one frame at the navigation-to-kick hand-off.
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	if (!ConfigureKickPhysics())
	{
		Fail(TEXT("Kick target cannot be configured as a simulated rigid body"));
		return false;
	}
	PrimaryComponentTick.TickGroup = TG_PrePhysics;
	Mesh->PrimaryComponentTick.AddPrerequisite(this, PrimaryComponentTick);
	SetComponentTickEnabled(true);
	UE_LOG(LogTemp, Log,
		TEXT("[SimInteraction] kick started humanoid=%s target=%s foot=%s impulse=%.1f kg*cm/s"),
		*Owner->GetName(), *InTarget->GetName(), InSpec.bRightFoot ? TEXT("right") : TEXT("left"),
		InSpec.ImpulseKgCmPerSecond);
	return true;
}

void UHumanoidInteractionComponent::TickKick(const float DeltaTime)
{
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Owner || !Mesh || !InteractionAnimInstance || !IsValid(Target))
	{
		Fail(TEXT("Kick lost its humanoid, target, or animation instance"));
		return;
	}
	const float SafeDelta = FMath::Max(DeltaTime, 0.0f);
	KickPhaseElapsedSeconds += SafeDelta;
	Owner->SetActorLocation(KickStartActorLocation, false, nullptr, ETeleportType::None);

	FVector FootTarget = KickStartFootWorld;
	float IKAlpha = 1.0f;
	if (KickPhase == EKickPhase::Windup)
	{
		const float Linear = FMath::Clamp(KickPhaseElapsedSeconds
			/ KickSpec.WindupSeconds, 0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, Linear, 2.0f);
		FootTarget = FMath::Lerp(KickStartFootWorld, KickWindupFootWorld, Alpha);
		IKAlpha = Alpha;
		Status.Phase = TEXT("windup");
		if (Linear >= 1.0f)
		{
			KickPhase = EKickPhase::Strike;
			KickPhaseElapsedSeconds = 0.0f;
		}
	}
	else if (KickPhase == EKickPhase::Strike)
	{
		const float Linear = FMath::Clamp(KickPhaseElapsedSeconds
			/ KickSpec.StrikeSeconds, 0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, Linear, 2.5f);
		FootTarget = FMath::Lerp(KickWindupFootWorld, KickContactFootWorld, Alpha);
		Status.Phase = TEXT("strike");
		if (!bKickImpulseApplied && Linear >= 0.78f)
		{
			if (UPrimitiveComponent* PhysicsRoot = KickPhysicsRoot.Get())
			{
				PhysicsRoot->WakeAllRigidBodies();
				PhysicsRoot->AddImpulseAtLocation(
					KickDirectionWorld * KickSpec.ImpulseKgCmPerSecond,
					KickContactPointWorld);
				bKickImpulseApplied = true;
				Status.bKickImpulseApplied = true;
			}
		}
		if (Linear >= 1.0f)
		{
			KickPhase = EKickPhase::Recover;
			KickPhaseElapsedSeconds = 0.0f;
		}
	}
	else if (KickPhase == EKickPhase::Recover)
	{
		const float Linear = FMath::Clamp(KickPhaseElapsedSeconds
			/ KickSpec.RecoverSeconds, 0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, Linear, 2.0f);
		FootTarget = FMath::Lerp(KickContactFootWorld, KickStartFootWorld, Alpha);
		IKAlpha = 1.0f - FMath::SmoothStep(0.75f, 1.0f, Linear);
		Status.Phase = TEXT("recover");
		if (Linear >= 1.0f)
		{
			InteractionAnimInstance->ClearKickFootTarget();
			Mesh->PrimaryComponentTick.RemovePrerequisite(this, PrimaryComponentTick);
			KickPhase = EKickPhase::None;
			bKickInteraction = false;
			bPhysicalSettling = true;
			SettlingElapsedSeconds = 0.0f;
			Status.State = EHumanoidInteractionState::Settling;
			Status.Phase = TEXT("target_settling");
			return;
		}
	}

	const FTransform ComponentTransform = Mesh->GetComponentTransform();
	const FVector FootComponent = ComponentTransform.InverseTransformPosition(FootTarget);
	const bool bLeft = !KickSpec.bRightFoot;
	const FVector HipWorld = Mesh->GetBoneLocation(
		ResolveMeshBone(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("hip"))),
		EBoneSpaces::WorldSpace);
	const FVector Side = FVector::CrossProduct(FVector::UpVector, KickDirectionWorld)
		.GetSafeNormal() * (KickSpec.bRightFoot ? 1.0f : -1.0f);
	const FVector KneePoleWorld = HipWorld + KickDirectionWorld * 55.0f
		+ Side * 10.0f - FVector::UpVector * 25.0f;
	InteractionAnimInstance->SetKickFootTargets(
		KickSpec.bRightFoot, FootComponent,
		ComponentTransform.InverseTransformPosition(KneePoleWorld),
		ComponentTransform.InverseTransformPosition(KickStartSupportFootWorld),
		ComponentTransform.InverseTransformPosition(KickSupportKneePoleWorld), IKAlpha);
	const FName Ankle = ResolveMeshBone(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("ankle")));
	const FVector CurrentFoot = Mesh->GetBoneLocation(Ankle, EBoneSpaces::WorldSpace);
	Status.KickFootTargetWorld = FootTarget;
	Status.KickFootErrorCm = FVector::Distance(CurrentFoot, FootTarget);
	Status.KickTargetDisplacementCm = FVector::Dist2D(
		KickInitialTargetLocation, Target->GetActorLocation());
	Status.KickActorDriftCm = FVector::Dist2D(
		KickStartActorLocation, Owner->GetActorLocation());
	Status.AnimationTimeSeconds = InteractionAnimInstance->GetCurrentTime();
	UpdateTargetRuntimeStatus();
	if (KickSpec.bDrawDebug && GetWorld())
	{
		DrawDebugSphere(GetWorld(), FootTarget, 4.0f, 10, FColor::Green, false, 0.0f);
		DrawDebugSphere(GetWorld(), KickContactPointWorld, 4.0f, 10, FColor::Red, false, 0.0f);
		DrawDebugLine(GetWorld(), HipWorld, KneePoleWorld,
			FColor::Cyan, false, 0.0f, 0, 1.5f);
	}
}

bool UHumanoidInteractionComponent::PrepareBoxing(
	AActor* InTarget, const FBoxingInteractionSpec& InSpec,
	const FVector& InApproachLocation, const float InAcceptanceRadiusCm)
{
	StopInteraction(false);
	Status = FHumanoidInteractionStatus();
	Status.Kind = TEXT("boxing");
	Status.Phase = TEXT("approach");
	Status.Mode = EHumanoidInteractionMode::Physical;
	if (!IsValid(InTarget) || InTarget == GetOwner())
	{
		Fail(TEXT("Boxing target must be a valid actor distinct from the humanoid"));
		return false;
	}
	if (!FMath::IsFinite(InAcceptanceRadiusCm) || InAcceptanceRadiusCm < 0.0f)
	{
		Fail(TEXT("Boxing approach acceptance radius cannot be negative"));
		return false;
	}
	Target = InTarget;
	BoxingSpec = InSpec;
	bBoxingInteraction = true;
	bPressButtonInteraction = false;
	bKickInteraction = false;
	bCarryInteraction = false;
	bPullInteraction = false;
	bDoorHandleReach = false;
	bModeActivated = false;
	ApproachLocation = InApproachLocation;
	ApproachAcceptanceRadiusCm = InAcceptanceRadiusCm;
	FVector Direction = InTarget->GetActorLocation() - GetOwner()->GetActorLocation();
	Direction.Z = 0.0f;
	PushSpec.PushDirection = Direction.GetSafeNormal();
	PushSpec.Mode = EHumanoidInteractionMode::Physical;
	Status.TargetName = InTarget->GetName();
	Status.State = EHumanoidInteractionState::Approaching;
	Status.Error.Reset();
	SetComponentTickEnabled(true);
	return true;
}

bool UHumanoidInteractionComponent::StartBoxing(
	AActor* InTarget, const FBoxingInteractionSpec& InSpec)
{
	return StartBoxingInternal(InTarget, InSpec);
}

bool UHumanoidInteractionComponent::PreparePressButton(
	AActor* InTarget, const FPressButtonInteractionSpec& InSpec,
	const FVector& InApproachLocation, const float InAcceptanceRadiusCm)
{
	StopInteraction(false);
	Status = FHumanoidInteractionStatus();
	Status.Kind = TEXT("press_button");
	Status.Phase = TEXT("approach");
	Status.Mode = EHumanoidInteractionMode::Animation;
	if (!IsValid(Cast<AWalkAnywhereButton>(InTarget)) || InTarget == GetOwner())
	{
		Fail(TEXT("Press-button target must be an AWalkAnywhereButton distinct from the humanoid"));
		return false;
	}
	if (!FMath::IsFinite(InAcceptanceRadiusCm) || InAcceptanceRadiusCm < 0.0f)
	{
		Fail(TEXT("Press-button approach acceptance radius cannot be negative"));
		return false;
	}
	Target = InTarget;
	PressButtonSpec = InSpec;
	bPressButtonInteraction = true;
	bBoxingInteraction = false;
	bKickInteraction = false;
	bCarryInteraction = false;
	bPullInteraction = false;
	bDoorHandleReach = false;
	bModeActivated = false;
	PushSpec.Mode = EHumanoidInteractionMode::Animation;
	ApproachLocation = InApproachLocation;
	ApproachAcceptanceRadiusCm = InAcceptanceRadiusCm;
	bPressButtonApproachAlignmentActive = false;
	PressButtonApproachAlignmentElapsedSeconds = 0.0f;
	PressButtonApproachAlignmentDurationSeconds = 0.0f;
	Status.TargetName = InTarget->GetName();
	Status.State = EHumanoidInteractionState::Approaching;
	Status.Error.Reset();
	SetComponentTickEnabled(true);
	return true;
}

bool UHumanoidInteractionComponent::StartPressButton(
	AActor* InTarget, const FPressButtonInteractionSpec& InSpec)
{
	// A direct start still needs a visible facing transition. Route it through
	// the same zero-distance approach state used by the navigation API instead
	// of snapping the whole actor on the first interaction frame.
	AActor* Owner = GetOwner();
	const AWalkAnywhereButton* Button = Cast<AWalkAnywhereButton>(InTarget);
	if (InSpec.bFaceTarget && Owner && IsValid(Button))
	{
		const FVector Direction = Button->GetPressDirectionWorld().GetSafeNormal2D();
		const float YawError = Direction.IsNearlyZero() ? 0.0f
			: FMath::Abs(FMath::FindDeltaAngleDegrees(
				Owner->GetActorRotation().Yaw, Direction.Rotation().Yaw));
		if (YawError > 0.25f)
		{
			return PreparePressButton(
				InTarget, InSpec, Owner->GetActorLocation(), 0.1f);
		}
	}
	return StartPressButtonInternal(InTarget, InSpec);
}

bool UHumanoidInteractionComponent::InitializeSingleHandAction(
	const FString& AnimationAsset, const bool bRightHand,
	const float BlendSeconds, FString& OutError)
{
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	const FName Shoulder = bRightHand ? RightShoulder : LeftShoulder;
	const FName Elbow = bRightHand ? RightElbow : LeftElbow;
	const FName Wrist = bRightHand ? RightWrist : LeftWrist;
	if (!Owner || !Mesh || AnimationAsset.IsEmpty()
		|| !ValidateArm(Shoulder, Elbow, Wrist, OutError))
	{
		if (OutError.IsEmpty()) OutError = TEXT("Single-hand action requires a valid humanoid, arm, and animation");
		return false;
	}
	if (ACharacter* Character = Cast<ACharacter>(Owner))
	{
		if (AController* Controller = Character->GetController()) Controller->StopMovement();
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			Movement->StopMovementImmediately();
			Movement->bOrientRotationToMovement = false;
			PrimaryComponentTick.AddPrerequisite(Movement, Movement->PrimaryComponentTick);
		}
	}
	SavedVisibilityBasedAnimTickOption = static_cast<uint8>(Mesh->VisibilityBasedAnimTickOption);
	bForcedPoseTick = true;
	Mesh->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
	InitialMeshRelativeLocation = Mesh->GetRelativeLocation();
	InitialMeshRelativeRotation = Mesh->GetRelativeRotation();
	AlignInteractionMeshBasis(Mesh, InitialMeshRelativeRotation, AnimationAsset);
	FPoseSnapshot EntryPoseSnapshot;
	Mesh->SnapshotPose(EntryPoseSnapshot);
	Mesh->SetAnimationMode(EAnimationMode::AnimationBlueprint);
	Mesh->SetAnimInstanceClass(UCarryInteractionAnimInstance::StaticClass());
	InteractionAnimInstance = Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance());
	if (!InteractionAnimInstance || !LoadCarryAnimation(AnimationAsset, true))
	{
		OutError = FString::Printf(TEXT("Single-hand action animation is missing or incompatible: %s"),
			*AnimationAsset);
		return false;
	}
	InteractionAnimInstance->ClearKickFootTarget();
	InteractionAnimInstance->ClearInteractionTargets();
	InteractionAnimInstance->SetConstrainRealBoneLengths(true);
	InteractionAnimInstance->SetInteractionHandMask(!bRightHand, bRightHand);
	// The procedural single-hand solver owns the visible arm motion. Keep its
	// neutral source pose fixed so a looping idle cannot move the two-bone IK
	// plane underneath a stationary button target and make the elbow change
	// branches between adjacent frames.
	const UAnimSequence* NeutralSequence = Cast<UAnimSequence>(
		InteractionAnimInstance->GetCurrentAsset());
	const float NeutralPoseTime = NeutralSequence
		? FMath::Min(1.0f / 30.0f, NeutralSequence->GetPlayLength()) : 0.0f;
	InteractionAnimInstance->SetPosition(NeutralPoseTime, false);
	InteractionAnimInstance->SetPlaying(false);
	InteractionAnimInstance->RequestPoseBlendFromSnapshot(EntryPoseSnapshot, BlendSeconds);
	// SetAnimInstanceClass resets the component pose immediately.  The mesh tick
	// prerequisite is installed below, so when an interaction is activated from
	// this component's tick the mesh has already evaluated for the current frame.
	// PrimeExternalPoseBlend makes the snapshot available to the new proxy before
	// PreUpdate; force one zero-time evaluation now so no capture frame can expose
	// the reset/reference pose between the old locomotion instance and the new
	// interaction instance.
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	FVector& FingerAxis = bRightHand ? RightFingerAxisInWrist : LeftFingerAxisInWrist;
	FVector& PalmAxis = bRightHand ? RightPalmAxisInWrist : LeftPalmAxisInWrist;
	if (!BuildHandReferenceFrame(Wrist, !bRightHand, FingerAxis, PalmAxis, CarryIdleSequence))
	{
		OutError = TEXT("Could not calibrate the active hand reference frame");
		return false;
	}
	PrimaryComponentTick.TickGroup = TG_PrePhysics;
	Mesh->PrimaryComponentTick.AddPrerequisite(this, PrimaryComponentTick);
	return true;
}

void UHumanoidInteractionComponent::DriveSingleHandTarget(
	const bool bRightHand, const FVector& WristTargetWorld,
	const FVector& PalmDirectionWorld, const float IKAlpha, const float CurlAlpha,
	const FVector& IndexFingerTargetWorld, const float IndexFingerIKAlpha)
{
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Mesh || !InteractionAnimInstance) return;
	const FTransform ComponentTransform = Mesh->GetComponentTransform();
	const FVector TargetComponent = ComponentTransform.InverseTransformPosition(WristTargetWorld);
	const FVector PalmComponent = ComponentTransform.InverseTransformVectorNoScale(
		PalmDirectionWorld).GetSafeNormal();
	const FVector FingerUpComponent = ComponentTransform.InverseTransformVectorNoScale(
		bPressButtonInteraction ? HandActionDirectionWorld : FVector::UpVector).GetSafeNormal();
	const FVector LeftComponent = bRightHand
		? Mesh->GetBoneLocation(LeftWrist, EBoneSpaces::ComponentSpace) : TargetComponent;
	const FVector RightComponent = bRightHand
		? TargetComponent : Mesh->GetBoneLocation(RightWrist, EBoneSpaces::ComponentSpace);
	InteractionAnimInstance->SetInteractionHandMask(!bRightHand, bRightHand);
	InteractionAnimInstance->SetInteractionTargets(
		LeftComponent, RightComponent,
		bRightHand ? FVector::ForwardVector : PalmComponent,
		bRightHand ? PalmComponent : FVector::ForwardVector,
		FingerUpComponent, LeftFingerAxisInWrist, RightFingerAxisInWrist,
		LeftPalmAxisInWrist, RightPalmAxisInWrist,
		IKAlpha, 1.0f, 1.08f, true,
		bRightHand ? 0.0f : CurlAlpha, bRightHand ? CurlAlpha : 0.0f,
		false, CurlAlpha > KINDA_SMALL_NUMBER, true);
	InteractionAnimInstance->ClearIndexFingerTargets();
	if (IndexFingerIKAlpha > KINDA_SMALL_NUMBER)
	{
		InteractionAnimInstance->SetIndexFingerTarget(
			bRightHand,
			ComponentTransform.InverseTransformPosition(IndexFingerTargetWorld),
			IndexFingerIKAlpha);
	}
	const FName Wrist = bRightHand ? RightWrist : LeftWrist;
	const FVector CurrentWrist = Mesh->GetBoneLocation(Wrist, EBoneSpaces::WorldSpace);
	Status.ActionHandTargetWorld = WristTargetWorld;
	if (bRightHand)
	{
		Status.RightHandTargetWorld = WristTargetWorld;
		Status.RightHandErrorCm = FVector::Distance(CurrentWrist, WristTargetWorld);
		Status.LeftHandErrorCm = 0.0f;
	}
	else
	{
		Status.LeftHandTargetWorld = WristTargetWorld;
		Status.LeftHandErrorCm = FVector::Distance(CurrentWrist, WristTargetWorld);
		Status.RightHandErrorCm = 0.0f;
	}
}

bool UHumanoidInteractionComponent::ConfigureBoxingPhysics()
{
	if (!IsValid(Target)) return false;
	TInlineComponentArray<UPrimitiveComponent*> Primitives;
	Target->GetComponents(Primitives);
	UPrimitiveComponent* PhysicsRoot = Cast<UPrimitiveComponent>(Target->GetRootComponent());
	if (!PhysicsRoot || Primitives.IsEmpty()) return false;
	SavedTargetPhysics.Reset();
	for (UPrimitiveComponent* Primitive : Primitives)
	{
		if (!IsValid(Primitive)) continue;
		FPrimitivePhysicsState& Saved = SavedTargetPhysics.AddDefaulted_GetRef();
		Saved.Primitive = Primitive;
		Saved.CollisionEnabled = Primitive->GetCollisionEnabled();
		Saved.Responses = Primitive->GetCollisionResponseToChannels();
		Saved.ObjectType = Primitive->GetCollisionObjectType();
		Saved.bSimulatePhysics = Primitive->IsSimulatingPhysics();
		Saved.MassKg = Primitive->GetMass();
		Saved.bMassOverride = Primitive->BodyInstance.bOverrideMass;
		Saved.bCanEverAffectNavigation = Primitive->CanEverAffectNavigation();
		Saved.DOFMode = static_cast<uint8>(Primitive->BodyInstance.DOFMode.GetValue());
		Saved.Parent = Primitive->GetAttachParent();
		Saved.Socket = Primitive->GetAttachSocketName();
		Saved.RelativeTransform = Primitive->GetRelativeTransform();
		Primitive->SetMobility(EComponentMobility::Movable);
		Primitive->SetCanEverAffectNavigation(false);
		if (Primitive == PhysicsRoot)
		{
			Primitive->SetCollisionObjectType(ECC_PhysicsBody);
			Primitive->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
			Primitive->SetCollisionResponseToChannel(ECC_WorldStatic, ECR_Block);
			Primitive->SetCollisionResponseToChannel(ECC_WorldDynamic, ECR_Block);
			Primitive->SetCollisionResponseToChannel(ECC_PhysicsBody, ECR_Block);
			Primitive->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore);
			Primitive->SetSimulatePhysics(true);
			if (BoxingSpec.PhysicalMassKg > KINDA_SMALL_NUMBER)
			{
				Primitive->SetMassOverrideInKg(NAME_None, BoxingSpec.PhysicalMassKg, true);
			}
		}
		else
		{
			Primitive->SetSimulatePhysics(false);
			Primitive->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
		}
	}
	for (FPrimitivePhysicsState& Saved : SavedTargetPhysics)
	{
		UPrimitiveComponent* Primitive = Saved.Primitive.Get();
		if (Primitive && Primitive != PhysicsRoot)
		{
			Primitive->WeldTo(PhysicsRoot);
			Saved.bWeldedForInteraction = true;
		}
	}
	if (SavedTargetPhysics.IsEmpty()) return false;
	bSavedTargetActorCollisionEnabled = Target->GetActorEnableCollision();
	bTargetActorCollisionConfigured = true;
	Target->SetActorEnableCollision(true);
	BoxingPhysicsRoot = PhysicsRoot;
	bModeActivated = true;
	return true;
}

bool UHumanoidInteractionComponent::StartBoxingInternal(
	AActor* InTarget, const FBoxingInteractionSpec& InSpec)
{
	StopInteraction(false);
	Status = FHumanoidInteractionStatus();
	Status.Kind = TEXT("boxing");
	Status.Phase = TEXT("windup");
	Status.Mode = EHumanoidInteractionMode::Physical;
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!IsValid(InTarget) || InTarget == Owner || !Owner || !Mesh
		|| InSpec.AnimationAsset.IsEmpty()
		|| !FMath::IsFinite(InSpec.StandOffCm) || InSpec.StandOffCm <= 0.0f
		|| !FMath::IsFinite(InSpec.FistSurfaceOffsetCm) || InSpec.FistSurfaceOffsetCm < 0.0f
		|| !FMath::IsFinite(InSpec.WindupDistanceCm) || InSpec.WindupDistanceCm < 0.0f
		|| !FMath::IsFinite(InSpec.WindupSeconds) || InSpec.WindupSeconds <= 0.0f
		|| !FMath::IsFinite(InSpec.StrikeSeconds) || InSpec.StrikeSeconds <= 0.0f
		|| !FMath::IsFinite(InSpec.RecoverSeconds) || InSpec.RecoverSeconds <= 0.0f
		|| !FMath::IsFinite(InSpec.ImpulseKgCmPerSecond) || InSpec.ImpulseKgCmPerSecond <= 0.0f
		|| !FMath::IsFinite(InSpec.PhysicalMassKg) || InSpec.PhysicalMassKg < 0.0f)
	{
		Fail(TEXT("Boxing specification has invalid target, animation, distance, timing, mass, or impulse"));
		return false;
	}
	const FBox Bounds = InTarget->GetComponentsBoundingBox(true);
	if (!Bounds.IsValid)
	{
		Fail(TEXT("Boxing target has no valid component bounds"));
		return false;
	}
	FVector Direction = Bounds.GetCenter() - Owner->GetActorLocation();
	Direction.Z = 0.0f;
	if (!Direction.Normalize()) Direction = Owner->GetActorForwardVector().GetSafeNormal2D();
	if (Direction.IsNearlyZero()) Direction = FVector::ForwardVector;
	if (InSpec.bFaceTarget)
	{
		FRotator Facing = Owner->GetActorRotation();
		Facing.Yaw = Direction.Rotation().Yaw;
		Owner->SetActorRotation(Facing);
	}
	Target = InTarget;
	BoxingSpec = InSpec;
	PushSpec.Mode = EHumanoidInteractionMode::Physical;
	bBoxingInteraction = true;
	bPressButtonInteraction = false;
	bKickInteraction = false;
	bCarryInteraction = false;
	bPullInteraction = false;
	bDoorHandleReach = false;
	bModeActivated = false;
	BoxingPhase = EBoxingPhase::Windup;
	BoxingPhaseElapsedSeconds = 0.0f;
	bBoxingImpulseApplied = false;
	HandActionDirectionWorld = Direction;
	HandActionStartActorLocation = Owner->GetActorLocation();
	HandActionInitialTargetLocation = InTarget->GetActorLocation();
	const FName Wrist = InSpec.bRightHand ? RightWrist : LeftWrist;
	const FName Shoulder = InSpec.bRightHand ? RightShoulder : LeftShoulder;
	HandActionStartWristWorld = Mesh->GetBoneLocation(Wrist, EBoneSpaces::WorldSpace);
	const FVector Extent = Bounds.GetExtent();
	const float DirectionalExtent = FMath::Abs(Direction.X) * Extent.X
		+ FMath::Abs(Direction.Y) * Extent.Y;
	HandActionContactPointWorld = Bounds.GetCenter() - Direction * DirectionalExtent;
	const float AutoHeight = Mesh->GetBoneLocation(Shoulder, EBoneSpaces::WorldSpace).Z
		- Bounds.Min.Z;
	HandActionContactPointWorld.Z = Bounds.Min.Z + FMath::Clamp(
		InSpec.ContactHeightCm >= 0.0f ? InSpec.ContactHeightCm : AutoHeight,
		2.0f, FMath::Max(2.0f, Bounds.GetSize().Z - 2.0f));
	HandActionContactWristWorld = HandActionContactPointWorld
		- Direction * InSpec.FistSurfaceOffsetCm;
	HandActionWindupWristWorld = HandActionStartWristWorld
		- Direction * InSpec.WindupDistanceCm;
	Status.TargetName = InTarget->GetName();
	Status.State = EHumanoidInteractionState::Active;
	Status.ActionContactPointWorld = HandActionContactPointWorld;
	Status.bActionTriggered = false;
	FString Error;
	if (!InitializeSingleHandAction(InSpec.AnimationAsset, InSpec.bRightHand, 0.20f, Error))
	{
		Fail(Error);
		return false;
	}
	if (!ConfigureBoxingPhysics())
	{
		Fail(TEXT("Boxing target cannot be configured as a simulated rigid body"));
		return false;
	}
	SetComponentTickEnabled(true);
	return true;
}

void UHumanoidInteractionComponent::TickBoxing(const float DeltaTime)
{
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Owner || !Mesh || !InteractionAnimInstance || !IsValid(Target))
	{
		Fail(TEXT("Boxing lost its humanoid, target, or animation instance"));
		return;
	}
	BoxingPhaseElapsedSeconds += FMath::Max(DeltaTime, 0.0f);
	Owner->SetActorLocation(HandActionStartActorLocation, false, nullptr, ETeleportType::None);
	FVector WristTarget = HandActionStartWristWorld;
	float IKAlpha = 1.0f;
	if (BoxingPhase == EBoxingPhase::Windup)
	{
		const float Linear = FMath::Clamp(BoxingPhaseElapsedSeconds / BoxingSpec.WindupSeconds, 0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, Linear, 2.0f);
		WristTarget = FMath::Lerp(HandActionStartWristWorld, HandActionWindupWristWorld, Alpha);
		IKAlpha = Alpha;
		Status.Phase = TEXT("windup");
		if (Linear >= 1.0f) { BoxingPhase = EBoxingPhase::Strike; BoxingPhaseElapsedSeconds = 0.0f; }
	}
	else if (BoxingPhase == EBoxingPhase::Strike)
	{
		const float Linear = FMath::Clamp(BoxingPhaseElapsedSeconds / BoxingSpec.StrikeSeconds, 0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, Linear, 3.0f);
		WristTarget = FMath::Lerp(HandActionWindupWristWorld, HandActionContactWristWorld, Alpha);
		Status.Phase = TEXT("strike");
		if (!bBoxingImpulseApplied && Linear >= 0.80f)
		{
			if (UPrimitiveComponent* PhysicsRoot = BoxingPhysicsRoot.Get())
			{
				PhysicsRoot->WakeAllRigidBodies();
				PhysicsRoot->AddImpulseAtLocation(
					HandActionDirectionWorld * BoxingSpec.ImpulseKgCmPerSecond,
					HandActionContactPointWorld);
				bBoxingImpulseApplied = true;
				Status.bActionTriggered = true;
			}
		}
		if (Linear >= 1.0f) { BoxingPhase = EBoxingPhase::Recover; BoxingPhaseElapsedSeconds = 0.0f; }
	}
	else if (BoxingPhase == EBoxingPhase::Recover)
	{
		const float Linear = FMath::Clamp(BoxingPhaseElapsedSeconds / BoxingSpec.RecoverSeconds, 0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, Linear, 2.0f);
		WristTarget = FMath::Lerp(HandActionContactWristWorld, HandActionStartWristWorld, Alpha);
		IKAlpha = 1.0f - FMath::SmoothStep(0.75f, 1.0f, Linear);
		Status.Phase = TEXT("recover");
		if (Linear >= 1.0f)
		{
			InteractionAnimInstance->ClearInteractionTargets();
			Mesh->PrimaryComponentTick.RemovePrerequisite(this, PrimaryComponentTick);
			BoxingPhase = EBoxingPhase::None;
			bBoxingInteraction = false;
			bPhysicalSettling = true;
			SettlingElapsedSeconds = 0.0f;
			Status.State = EHumanoidInteractionState::Settling;
			Status.Phase = TEXT("target_settling");
			return;
		}
	}
	DriveSingleHandTarget(BoxingSpec.bRightHand, WristTarget,
		HandActionDirectionWorld, IKAlpha, 1.0f);
	Status.ActionContactPointWorld = HandActionContactPointWorld;
	Status.ActionTargetDisplacementCm = FVector::Dist2D(
		HandActionInitialTargetLocation, Target->GetActorLocation());
	Status.AnimationTimeSeconds = InteractionAnimInstance->GetCurrentTime();
	UpdateTargetRuntimeStatus();
	if (BoxingSpec.bDrawDebug && GetWorld())
	{
		DrawDebugSphere(GetWorld(), WristTarget, 4.0f, 10, FColor::Green, false, 0.0f);
		DrawDebugSphere(GetWorld(), HandActionContactPointWorld, 4.0f, 10, FColor::Red, false, 0.0f);
	}
}

bool UHumanoidInteractionComponent::StartPressButtonInternal(
	AActor* InTarget, const FPressButtonInteractionSpec& InSpec)
{
	StopInteraction(false);
	Status = FHumanoidInteractionStatus();
	Status.Kind = TEXT("press_button");
	Status.Phase = TEXT("reach");
	Status.Mode = EHumanoidInteractionMode::Animation;
	AWalkAnywhereButton* Button = Cast<AWalkAnywhereButton>(InTarget);
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!IsValid(Button) || Button == Owner || !Owner || !Mesh
		|| InSpec.AnimationAsset.IsEmpty()
		|| !FMath::IsFinite(InSpec.StandOffCm) || InSpec.StandOffCm <= 0.0f
		|| !FMath::IsFinite(InSpec.PreferredArmExtension)
		|| InSpec.PreferredArmExtension < 0.5f
		|| InSpec.PreferredArmExtension > 0.98f
		|| !FMath::IsFinite(InSpec.PalmSurfaceOffsetCm) || InSpec.PalmSurfaceOffsetCm < 0.0f
		|| !FMath::IsFinite(InSpec.IndexFingerReachCm) || InSpec.IndexFingerReachCm <= 0.0f
		|| !FMath::IsFinite(InSpec.ReachSeconds) || InSpec.ReachSeconds <= 0.0f
		|| !FMath::IsFinite(InSpec.PressSeconds) || InSpec.PressSeconds <= 0.0f
		|| !FMath::IsFinite(InSpec.HoldSeconds) || InSpec.HoldSeconds < 0.0f
		|| !FMath::IsFinite(InSpec.RecoverSeconds) || InSpec.RecoverSeconds <= 0.0f)
	{
		Fail(TEXT("Press-button specification has invalid target, animation, distance, or timing"));
		return false;
	}
	Button->SetPressAlpha(0.0f);
	const FVector Direction = Button->GetPressDirectionWorld().GetSafeNormal();
	if (Direction.IsNearlyZero())
	{
		Fail(TEXT("Button has no valid press direction"));
		return false;
	}
	Target = Button;
	PressButtonSpec = InSpec;
	PushSpec.Mode = EHumanoidInteractionMode::Animation;
	bPressButtonInteraction = true;
	bBoxingInteraction = false;
	bKickInteraction = false;
	bCarryInteraction = false;
	bPullInteraction = false;
	bDoorHandleReach = false;
	bModeActivated = false;
	PressButtonPhase = EPressButtonPhase::Reach;
	PressButtonPhaseElapsedSeconds = 0.0f;
	PressButtonPressProgress = 0.0f;
	HandActionDirectionWorld = Direction;
	HandActionStartActorLocation = Owner->GetActorLocation();
	ResolveInteractionRig();
	const FName Wrist = InSpec.bRightHand ? RightWrist : LeftWrist;
	if (!HumanoidRig::ResolvePressContact(*Mesh, !InSpec.bRightHand, ButtonContact))
	{
		Fail(TEXT("Button requires a fingertip binding or measurable hand geometry"));
		return false;
	}
	HandActionStartWristWorld = Mesh->GetSocketLocation(Wrist);
	HandActionStartFingerWorld = ButtonContact.WorldPosition(*Mesh);
	HandActionContactPointWorld = Button->GetContactWorldLocation();
	const float Backoff = FMath::Max(ButtonContact.WristReachCm, InSpec.PalmSurfaceOffsetCm + InSpec.IndexFingerReachCm);
	HandActionContactWristWorld = HandActionContactPointWorld - Direction * Backoff;
	ButtonPressedWristWorld = HandActionContactWristWorld
		+ Direction * Button->GetPressTravelCm();
	Status.TargetName = Button->GetName();
	Status.State = EHumanoidInteractionState::Active;
	Status.ActionContactPointWorld = HandActionContactPointWorld;
	Status.bActionTriggered = false;
	FString Error;
	float InteractionBlendSeconds = 0.5f;
	if (UAnimActionComponent* AnimationComponent =
		Owner->FindComponentByClass<UAnimActionComponent>())
	{
		// The interaction hand-off must use the same transition configured for
		// ordinary animation queues.  A hard-coded short blend is what caused a
		// visible locomotion-to-button snap in the previous implementation.
		InteractionBlendSeconds = AnimationComponent->GetTransitionDuration();
	}
	PressButtonTransitionSeconds = InteractionBlendSeconds;
	const UAnimSequence* Clip = UHumanoidInteractionLibrary::ResolveInteractionClip(Owner, InSpec.AnimationAsset, Error);
	if (!Clip || !InitializeSingleHandAction(Clip->GetPathName(), InSpec.bRightHand, InteractionBlendSeconds, Error))
	{
		Fail(Error);
		return false;
	}
	InteractionAnimInstance->SetTaskStableArmBasis(true);
	SetComponentTickEnabled(true);
	return true;
}

void UHumanoidInteractionComponent::TickPressButton(const float DeltaTime)
{
	AWalkAnywhereButton* Button = Cast<AWalkAnywhereButton>(Target);
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!IsValid(Button) || !Owner || !Mesh || !InteractionAnimInstance)
	{
		Fail(TEXT("Press-button interaction lost its humanoid, button, or animation instance"));
		return;
	}
	PressButtonPhaseElapsedSeconds += FMath::Max(DeltaTime, 0.0f);
	Owner->SetActorLocation(HandActionStartActorLocation, false, nullptr, ETeleportType::None);
	FVector WristTarget = HandActionStartWristWorld;
	FVector FingerTarget = HandActionStartFingerWorld;
	float IKAlpha = 1.0f;
	float FingerIKAlpha = 1.0f;
	const FName Wrist = PressButtonSpec.bRightHand ? RightWrist : LeftWrist;
	const FVector ActualTip = ButtonContact.WorldPosition(*Mesh);
	Status.ButtonHandContactWorld = ActualTip;
	const FVector WristToTip = ActualTip - Mesh->GetSocketLocation(Wrist);
	if (PressButtonPhase == EPressButtonPhase::Reach)
	{
		// The hand may not finish reaching before the configured whole-body
		// transition. Use the longer duration so neither the pose nor IK can jump
		// ahead of the humanoid's public transition setting.
		const float ReachDuration = FMath::Max(
			PressButtonSpec.ReachSeconds, PressButtonTransitionSeconds);
		const float Linear = FMath::Clamp(
			PressButtonPhaseElapsedSeconds / FMath::Max(ReachDuration, KINDA_SMALL_NUMBER),
			0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, Linear, 2.0f);
		WristTarget = FMath::Lerp(HandActionStartWristWorld, HandActionContactWristWorld, Alpha);
		FingerTarget = FMath::Lerp(
			HandActionStartFingerWorld, HandActionContactPointWorld, Alpha);
		IKAlpha = Alpha;
		FingerIKAlpha = Alpha;
		Status.Phase = TEXT("reach");
		if (Linear >= 1.0f) { PressButtonPhase = EPressButtonPhase::Press; PressButtonPhaseElapsedSeconds = 0.0f; }
	}
	else if (PressButtonPhase == EPressButtonPhase::Press)
	{
		const float Linear = FMath::Clamp(PressButtonPhaseElapsedSeconds / PressButtonSpec.PressSeconds, 0.0f, 1.0f);
		const float DesiredAlpha = FMath::InterpEaseInOut(0.0f, 1.0f, Linear, 2.0f);
		FingerTarget = FMath::Lerp(HandActionContactPointWorld,
			HandActionContactPointWorld + HandActionDirectionWorld * Button->GetPressTravelCm(),
			DesiredAlpha);
		const float Travel = Button->GetPressTravelCm();
		const FVector Displacement = ActualTip - HandActionContactPointWorld;
		const float Depth = FVector::DotProduct(Displacement, HandActionDirectionWorld);
		const FVector Lateral = Displacement - Depth * HandActionDirectionWorld;
		const float ContactTolerance = FMath::Min(0.3f, 0.1f * Travel);
		if (Lateral.Size() <= Button->GetFaceRadiusCm())
		{
			const float ContactAlpha = FMath::Clamp((Depth + ContactTolerance) / Travel, 0.f, DesiredAlpha);
			PressButtonPressProgress = FMath::Max(PressButtonPressProgress, ContactAlpha);
		}
		Button->SetPressAlpha(PressButtonPressProgress);
		WristTarget = FMath::Lerp(HandActionContactWristWorld,
			ButtonPressedWristWorld, PressButtonPressProgress);
		Status.Phase = TEXT("press");
		if (Button->IsPressed()) Status.bActionTriggered = true;
		if (PressButtonPressProgress >= 1.0f - KINDA_SMALL_NUMBER)
		{
			PressButtonPhase = EPressButtonPhase::Hold;
			PressButtonPhaseElapsedSeconds = 0.0f;
		}
		else if (PressButtonPhaseElapsedSeconds > PressButtonSpec.PressSeconds * 3.0f)
		{
			Fail(TEXT("Hand contact did not depress the button through its full travel"));
			return;
		}
	}
	else if (PressButtonPhase == EPressButtonPhase::Hold)
	{
		Button->SetPressAlpha(1.0f);
		WristTarget = ButtonPressedWristWorld;
		FingerTarget = HandActionContactPointWorld
			+ HandActionDirectionWorld * Button->GetPressTravelCm();
		Status.Phase = TEXT("hold");
		if (PressButtonPhaseElapsedSeconds >= PressButtonSpec.HoldSeconds)
		{
			PressButtonPhase = EPressButtonPhase::Recover;
			PressButtonPhaseElapsedSeconds = 0.0f;
		}
	}
	else if (PressButtonPhase == EPressButtonPhase::Recover)
	{
		const float Linear = FMath::Clamp(PressButtonPhaseElapsedSeconds / PressButtonSpec.RecoverSeconds, 0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, Linear, 2.0f);
		Button->SetPressAlpha(1.0f - Alpha);
		WristTarget = FMath::Lerp(ButtonPressedWristWorld, HandActionStartWristWorld, Alpha);
		FingerTarget = FMath::Lerp(
			HandActionContactPointWorld + HandActionDirectionWorld * Button->GetPressTravelCm(),
			HandActionStartFingerWorld, Alpha);
		// Once the hand has nearly returned, withdraw the task-space constraint
		// smoothly. The click solver blends the effector in task space and resolves
		// the rigid chain at every alpha, so the fade cannot pass through a stretched
		// or hyperextended local-rotation interpolation.
		IKAlpha = 1.0f - FMath::SmoothStep(0.60f, 1.0f, Linear);
		FingerIKAlpha = IKAlpha;
		Status.Phase = TEXT("release");
		if (Linear >= 1.0f)
		{
			Button->SetPressAlpha(0.0f);
			Status.ButtonPressAlpha = 0.0f;
			Status.Phase = TEXT("released");
			StopInteraction(false);
			return;
		}
	}
	// Close the loop on the displayed material point, including any finger motion.
	WristTarget = FMath::Lerp(WristTarget, FingerTarget - WristToTip, FingerIKAlpha);
	const FVector JointTarget = ButtonContact.Distal.IsNone() ? FVector::ZeroVector
		: Mesh->GetSocketLocation(ButtonContact.Distal) + FingerTarget - ActualTip;
	DriveSingleHandTarget(PressButtonSpec.bRightHand, WristTarget,
		-FVector::UpVector, IKAlpha, 0.f, JointTarget, ButtonContact.Distal.IsNone() ? 0.f : FingerIKAlpha);
	Status.ActionContactPointWorld = Button->GetContactWorldLocation();
	Status.ButtonPressAlpha = Button->GetPressAlpha();
	Status.AnimationTimeSeconds = InteractionAnimInstance->GetCurrentTime();
	if (PressButtonSpec.bDrawDebug && GetWorld())
	{
		DrawDebugSphere(GetWorld(), WristTarget, 4.0f, 10, FColor::Green, false, 0.0f);
		DrawDebugSphere(GetWorld(), Button->GetContactWorldLocation(), 4.0f, 10, FColor::Red, false, 0.0f);
		DrawDebugSphere(GetWorld(), FingerTarget, 3.0f, 8, FColor::Blue, false, 0.0f);
	}
}

namespace
{
double DoorContactTime(bool bPullDoor)
{
	return bPullDoor ? 3.13 : 1.83;
}

UAnimSequence* DoorClip(AActor* Owner, bool bBackSide, bool bPullDoor, FString& Error)
{
	const FString Slot = FString::Printf(TEXT("door_%s_%s"), bPullDoor ? TEXT("pull") : TEXT("push"),
		bBackSide ? TEXT("back") : TEXT("front"));
	UAnimActionComponent* Actions = UHumanoidAnimationLibrary::GetOrCreate(Owner);
	return Actions ? Actions->LoadSequence(Slot, Error) : nullptr;
}
}

FPushApproachResult UHumanoidInteractionLibrary::ComputeDoorApproach(AActor* Humanoid, AActor* Door,
	bool bBackSide, bool bPullDoor, bool bUseHandle, float StanceNormalDistanceCm)
{
	FPushApproachResult Result;
	AWalkAnywhereHingedDoor* Hinged = Cast<AWalkAnywhereHingedDoor>(Door);
	USkeletalMeshComponent* Mesh = IsValid(Humanoid) ? Humanoid->FindComponentByClass<USkeletalMeshComponent>() : nullptr;
	const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	if (!Hinged || !Asset || !FMath::IsFinite(StanceNormalDistanceCm) || StanceNormalDistanceCm <= 0.f)
	{
		Result.Error = TEXT("Door stance requires a bound mesh, hinged door and positive standoff");
		return Result;
	}
	const UAnimSequence* Clip = DoorClip(Humanoid, bBackSide, bPullDoor, Result.Error);
	if (!Clip) return Result;
	const auto Sample = [&](FName Bone, FTransform& Out)
	{
		return GetSequenceComponentTransformAtTime(Clip, Bone, DoorContactTime(bPullDoor), Out);
	};
	const auto ArmBone = [&](const TCHAR* Role)
	{
		return HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(!bBackSide, Role));
	};
	FTransform Shoulder, Elbow, Wrist, Pelvis;
	if (!Sample(ArmBone(TEXT("shoulder")), Shoulder) || !Sample(ArmBone(TEXT("elbow")), Elbow)
		|| !Sample(ArmBone(TEXT("wrist")), Wrist) || !Sample(ResolveMeshBone(Mesh, TEXT("pelvis")), Pelvis))
	{
		Result.Error = TEXT("Door contact pose requires a mapped pelvis, shoulder, elbow and wrist");
		return Result;
	}
	// Solve the horizontal stance in the contact frame, before navigation. Using the
	// same sampled pose here and at handoff avoids dependence on the current gait phase.
	const FVector Origin = Hinged->GetActorLocation();
	const FVector Outward = Hinged->GetActorForwardVector().GetSafeNormal2D() * (bBackSide ? -1. : 1.);
	const FVector Right = Hinged->GetActorRightVector().GetSafeNormal2D();
	const FVector Facing = -Outward;
	const FVector Contact = bUseHandle ? Hinged->GetHandleWorldLocation(bBackSide)
		: Hinged->GetPushContactWorldLocation(bBackSide);
	const FVector ClipForward = InteractionClipForward(*Asset, *Clip);
	const FQuat ToWorld = FRotator(0., Facing.Rotation().Yaw - ClipForward.Rotation().Yaw, 0.).Quaternion();
	const FVector Scale = Mesh->GetComponentScale();
	const auto MapVector = [&](FVector V) { return ToWorld.RotateVector(Scale * V); };
	TOptional<double> SoleZ;
	for (bool bLeft : {true, false})
	{
		const auto Leg = HumanoidRig::ResolveLeg(*Asset, bLeft);
		const auto Sole = HumanoidRig::ResolveSolePoint(*Asset, bLeft, Leg);
		FTransform Ankle;
		if (!Sole || !Sample(Leg.Ankle, Ankle)) continue;
		const double Z = MapVector(Ankle.TransformPosition(*Sole)).Z;
		SoleZ = SoleZ ? FMath::Min(*SoleZ, Z) : Z;
	}
	if (!SoleZ)
	{
		Result.Error = TEXT("Door approach could not locate a support foot in the contact pose");
		return Result;
	}
	FVector Palm = FVector::ZeroVector;
	int32 PointCount = 0;
	for (const FName Knuckle : ResolveKnuckles(*Mesh, !bBackSide))
	{
		FTransform Joint;
		if (Sample(Knuckle, Joint)) { Palm += Joint.GetLocation(); ++PointCount; }
	}
	if (PointCount > 1) Palm /= PointCount;
	else
	{
		FVector Fingers, Normal, Centre;
		if (!HumanoidRig::ResolveRigidHandAxes(*Asset, ArmBone(TEXT("wrist")), !bBackSide, Fingers, Normal, &Centre))
		{
			Result.Error = TEXT("Door approach could not locate the grasp region");
			return Result;
		}
		Palm = Wrist.TransformPosition(Centre);
	}
	FVector ShoulderOffset = MapVector(Shoulder.GetLocation() - Pelvis.GetLocation());
	ShoulderOffset.Z = MapVector(Shoulder.GetLocation()).Z - *SoleZ;
	const FVector WristGoal = Contact - MapVector(Palm - Wrist.GetLocation());
	const double Reach = MapVector(Shoulder.GetLocation() - Elbow.GetLocation()).Size()
		+ MapVector(Elbow.GetLocation() - Wrist.GetLocation()).Size();
	const double HeightDelta = WristGoal.Z - (Origin.Z + ShoulderOffset.Z);
	if (FMath::Abs(HeightDelta) >= Reach || Reach <= UE_SMALL_NUMBER)
	{
		Result.Error = FString::Printf(TEXT("Door handle outside arm span at planted height (height %.1f, reach %.1f cm)"),
			HeightDelta, Reach);
		return Result;
	}
	const double Lateral = FVector::DotProduct(Contact - Origin, Right);
	const ACharacter* Character = Cast<ACharacter>(Humanoid);
	const UCapsuleComponent* Capsule = Character ? Character->GetCapsuleComponent() : nullptr;
	const double Radius = Capsule ? Capsule->GetScaledCapsuleRadius() : 0.;
	const double PreferredLateral = bPullDoor ? Lateral + FMath::Sign(Lateral) * Radius : Lateral * .6;
	const FVector Preferred = Origin + Outward * StanceNormalDistanceCm + Right * PreferredLateral;
	FVector Centre = WristGoal - ShoulderOffset;
	Centre.Z = Origin.Z;
	// Reserve elbow flexion and alignment tolerance. The user-selected approach distance
	// remains the preference anywhere inside the reach disc.
	const double HorizontalReach = .85 * FMath::Sqrt(FMath::Square(Reach) - FMath::Square(HeightDelta));
	Result.Location = Centre + (Preferred - Centre).GetClampedToMaxSize(HorizontalReach);
	Result.PushDirection = Facing;
	Result.bValid = true;
	UE_LOG(LogTemp, Display, TEXT("[SimInteraction] door contact stance: arm=%.2f height=%.2f radius=%.2f preferred=%s planned=%s"),
		Reach, HeightDelta, HorizontalReach, *Preferred.ToCompactString(), *Result.Location.ToCompactString());
	return Result;
}

bool UHumanoidInteractionComponent::StartDoorHandleReach(
	AActor* Door, const bool bBackSide, const bool bPullDoor,
	const bool bCloseDoor,
	const bool bUseHandle, const float OpenAngleDegrees,
	const float StanceNormalDistanceCm)
{
	StopInteraction(false);
	Status = FHumanoidInteractionStatus();
	Status.Kind = TEXT("door");
	Status.Phase = TEXT("aligning_to_door");
	Status.Mode = EHumanoidInteractionMode::Animation;
	AWalkAnywhereHingedDoor* HingedDoor = Cast<AWalkAnywhereHingedDoor>(Door);
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!IsValid(HingedDoor) || !Owner || !Mesh || !Mesh->GetSkeletalMeshAsset()
		|| !FMath::IsFinite(OpenAngleDegrees)
		|| OpenAngleDegrees < 70.0f || OpenAngleDegrees > 120.0f
		|| !FMath::IsFinite(StanceNormalDistanceCm)
		|| StanceNormalDistanceCm <= 0.f)
	{
		Fail(TEXT("Door interaction requires a hinged door, skeletal mesh, valid angle and stance distance"));
		return false;
	}
	if (bPullDoor && !bUseHandle)
	{
		Fail(TEXT("A pull-door interaction requires a handle"));
		return false;
	}
	FString ClipError;
	UAnimSequence* LoadedDoorActionSequence = DoorClip(Owner, bBackSide, bPullDoor, ClipError);
	if (!LoadedDoorActionSequence)
	{
		Fail(ClipError.IsEmpty() ? TEXT("Door action catalog unavailable") : ClipError);
		return false;
	}
	DoorSwingAnimationAsset = LoadedDoorActionSequence->GetPathName();
	if (ACharacter* Character = Cast<ACharacter>(Owner))
	{
		if (AController* Controller = Character->GetController()) Controller->StopMovement();
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			Movement->StopMovementImmediately();
			Movement->bOrientRotationToMovement = false;
		}
	}
	const FVector FrameNormal = HingedDoor->GetActorForwardVector().GetSafeNormal2D();
	const FVector DoorRight = HingedDoor->GetActorRightVector().GetSafeNormal2D();
	if (FrameNormal.IsNearlyZero() || DoorRight.IsNearlyZero())
	{
		Fail(TEXT("Door has no valid frame basis"));
		return false;
	}
	ResolveInteractionRig();
	bDoorRightHand = bBackSide;
	const FName ActiveShoulder = bDoorRightHand ? RightShoulder : LeftShoulder;
	const FName ActiveElbow = bDoorRightHand ? RightElbow : LeftElbow;
	const FName ActiveWrist = bDoorRightHand ? RightWrist : LeftWrist;
	FString BoneError;
	if (!ValidateArm(ActiveShoulder, ActiveElbow, ActiveWrist, BoneError))
	{
		Fail(BoneError);
		return false;
	}
	const FPushApproachResult Approach = UHumanoidInteractionLibrary::ComputeDoorApproach(
		Owner, Door, bBackSide, bPullDoor, bUseHandle, StanceNormalDistanceCm);
	if (!Approach.bValid)
	{
		Fail(Approach.Error);
		return false;
	}
	DoorAlignmentStartActorLocation = Owner->GetActorLocation();
	DoorAlignmentTargetActorLocation = Approach.Location;
	DoorAlignmentTargetActorLocation.Z = DoorAlignmentStartActorLocation.Z;
	const FVector AlignmentDelta = DoorAlignmentTargetActorLocation
		- DoorAlignmentStartActorLocation;
	const float NormalCorrectionCm = FVector::DotProduct(AlignmentDelta, FrameNormal);
	const float LateralCorrectionCm = FVector::DotProduct(AlignmentDelta, DoorRight);
	if (FMath::Abs(NormalCorrectionCm) > 75.0f
		|| FMath::Abs(LateralCorrectionCm) > 70.0f)
	{
		Fail(FString::Printf(TEXT(
			"Door stance correction is unsafe (normal %.1f cm, lateral %.1f cm)"),
			NormalCorrectionCm, LateralCorrectionCm));
		return false;
	}
	DoorAlignmentStartActorRotation = Owner->GetActorRotation();
	// The lateral pull offset keeps the leaf clear of the capsule; it must not
	// determine torso heading.  Both push and pull interact face-on with the
	// leaf, then retain that heading through the doorway.  Pointing a pull
	// actor diagonally at the handle made it sidestep across the threshold.
	DoorAlignmentTargetActorRotation = DoorAlignmentStartActorRotation;
	DoorAlignmentTargetActorRotation.Yaw = Approach.PushDirection.Rotation().Yaw;
	const float PlanarStanceErrorCm = FVector::Dist2D(
		DoorAlignmentStartActorLocation, DoorAlignmentTargetActorLocation);
	const float StanceYawErrorDegrees = FMath::Abs(FMath::FindDeltaAngleDegrees(
		DoorAlignmentStartActorRotation.Yaw,
		DoorAlignmentTargetActorRotation.Yaw));
	// Positioning belongs to navigation/Motion Matching.  Refuse a loose handoff
	// instead of concealing it with an actor transform that makes planted feet
	// slide across the floor.
	if (PlanarStanceErrorCm > 8.0f || StanceYawErrorDegrees > 18.0f)
	{
		Fail(FString::Printf(TEXT(
			"Door locomotion handoff is outside stance tolerance "
			"(position %.1f cm, yaw %.1f deg)"),
			PlanarStanceErrorCm, StanceYawErrorDegrees));
		return false;
	}
	Target = HingedDoor;
	bDoorHandleReach = true;
	bDoorHandleBackSide = bBackSide;
	bDoorPull = bPullDoor;
	bDoorClosing = bCloseDoor;
	bDoorUseHandle = bUseHandle;
	DoorInteractionPhase = EDoorInteractionPhase::Align;
	DoorPhaseElapsedSeconds = 0.0f;
	// Positive yaw swings the leaf toward the +X side of this procedural door.
	// Therefore a pull opens toward the humanoid and a push opens away from it.
	DoorInitialOpenAngleDegrees = HingedDoor->GetSignedOpenAngleDegrees();
	DoorTargetOpenAngleDegrees = bCloseDoor ? 0.0f : (bPullDoor
		? (bBackSide ? -OpenAngleDegrees : OpenAngleDegrees)
		: (bBackSide ? OpenAngleDegrees : -OpenAngleDegrees));
	DoorPassiveWristTargetWorld = FVector::ZeroVector;
	DoorReachWristToKnucklesWorld = FVector::ZeroVector;
	bDoorReachWristOffsetValid = false;
	bDoorSwingAnimationStarted = false;
	bDoorHandleReleased = false;
	// Use the full-body Mixamo door actions as the authored motion base.  Runtime
	// translation remains owned by CharacterMovement and the door-follow step;
	// task-space IK below only corrects the contact wrist onto the live handle.
	if (bPullDoor)
	{
		// Opening Door Inwards: authored reach starts near frame 75, palm
		// contact settles near frame 94, the leaf impulse starts near frame 100,
		// and the hand releases before the step-around finishes.
		DoorActionReachStartSeconds = 2.50f;
		DoorActionContactSeconds = DoorContactTime(bPullDoor);
		DoorActionSwingStartSeconds = 3.33f;
		// The source visibly withdraws near frame 134, but the moving leaf reaches
		// the shoulder envelope about 0.3 s earlier in the V2 trajectory. Start
		// fading the contact at that first clearance boundary so CharacterMovement
		// can execute the authored step-around instead of holding the leaf against
		// the still-grasping body. The 0.75 s fade below keeps the release smooth.
		DoorActionReleaseSeconds = 4.10f;
		DoorActionEndSeconds = 5.83f;
	}
	else
	{
		// Open Door Outwards: omit its pre-action idle and late arm withdrawal.
		// Keeping the wrist pinned while the source retracts its arm was the
		// source of the visible elbow flip in the old implementation.
		DoorActionReachStartSeconds = 1.10f;
		DoorActionContactSeconds = DoorContactTime(bPullDoor);
		DoorActionSwingStartSeconds = 2.00f;
		DoorActionReleaseSeconds = 3.35f;
		DoorActionEndSeconds = 3.35f;
	}
	DoorActionCurrentSeconds = DoorActionReachStartSeconds;
	DoorHandleReferenceOffsetWorld = FVector::ZeroVector;
	DoorHandleReferenceFingerDirectionWorld = FVector::UpVector;
	DoorHandleReferenceAuthoredFingerWorld = FVector::UpVector;
	DoorHandleReferenceAuthoredPalmWorld = FVector::ForwardVector;
	DoorHandleReferenceLeafRotationWorld = FQuat::Identity;
	bDoorHandleReferenceCaptured = false;
	DoorGroundAlignmentOffsetCm = 0.0f;
	bDoorBodyFollowActive = false;
	DoorBodyFollowStartActorLocation = Owner->GetActorLocation();
	DoorBodyFollowInitialContactWorld = FVector::ZeroVector;
	DoorBodyFollowReleaseActorLocation = FVector::ZeroVector;
	bDoorBodyFollowReleaseLocationCaptured = false;
	DoorBodyFollowNormalWorld = FrameNormal.GetSafeNormal2D();
	DoorBodyFollowSafetyOffsetWorld = FVector::ZeroVector;
	HingedDoor->SetHandlePressAlpha(0.0f);
	if (!bCloseDoor)
	{
		HingedDoor->SetOpenAngleDegrees(0.0f);
	}
	HingedDoor->SetHandlesVisible(bUseHandle);
	// A close begins with the leaf already across the aperture.  During the
	// hand-controlled reverse action, body clearance is enforced by the
	// swept visible-body test below.  Keeping the leaf's pawn collision enabled
	// here can shove the capsule away before that test has a chance to advance
	// the V2 reverse reach, so enable it only when the shut leaf has settled.
	HingedDoor->SetLeafBlocksPawn(!bCloseDoor);
	bCarryInteraction = false;
	bPullInteraction = false;
	bModeActivated = false;
	ElapsedSeconds = 0.0f;
	CarryGroundAlignmentOffsetCm = 0.0f;
	Status.TargetName = Door->GetName();
	Status.State = EHumanoidInteractionState::Active;
	SavedVisibilityBasedAnimTickOption = static_cast<uint8>(Mesh->VisibilityBasedAnimTickOption);
	bForcedPoseTick = true;
	Mesh->VisibilityBasedAnimTickOption =
		EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
	InitialMeshRelativeLocation = Mesh->GetRelativeLocation();
	InitialMeshRelativeRotation = Mesh->GetRelativeRotation();
	DoorActionMeshRelativeLocation = InitialMeshRelativeLocation;
	DoorActionSequence = nullptr;
	DoorActionRootAtSwingStart = FTransform::Identity;
	DoorActionAuthoredRootDeltaWorld = FVector::ZeroVector;
	DoorActionAuthoredRootAtReleaseDeltaWorld = FVector::ZeroVector;
	FVector EntryPelvisComponent = FVector::ZeroVector;
	const FName Pelvis = ResolveMeshBone(Mesh, TEXT("pelvis"));
	const bool bHasEntryPelvis = !Pelvis.IsNone();
	if (bHasEntryPelvis)
	{
		Mesh->RefreshBoneTransforms();
		EntryPelvisComponent = Mesh->GetBoneLocation(Pelvis, EBoneSpaces::ComponentSpace);
	}
	AlignInteractionMeshBasis(Mesh, InitialMeshRelativeRotation, DoorSwingAnimationAsset);
	FPoseSnapshot EntryPoseSnapshot;
	Mesh->SnapshotPose(EntryPoseSnapshot);
	Mesh->SetAnimationMode(EAnimationMode::AnimationBlueprint);
	Mesh->SetAnimInstanceClass(UCarryInteractionAnimInstance::StaticClass());
	InteractionAnimInstance = Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance());
	if (!InteractionAnimInstance || !LoadedDoorActionSequence
		|| !LoadCarryAnimation(DoorSwingAnimationAsset, false))
	{
		Fail(FString::Printf(TEXT("Door action animation is missing or incompatible: %s"),
			*DoorSwingAnimationAsset));
		return false;
	}
	if (bCloseDoor && FMath::Abs(HingedDoor->GetSignedOpenAngleDegrees()) < 70.0f)
	{
		Fail(TEXT("A close-door interaction requires a leaf already open by at least 70 degrees"));
		return false;
	}
	DoorActionSequence = LoadedDoorActionSequence;
	// DataConversionV2 retains authored locomotion on the SMPL-X root. Door
	// interactions lock skeletal root translation so collision remains owned by
	// CharacterMovement; record this trajectory in engine units before choosing
	// the collision-aware body-follow policy. It also guards against silently
	// treating metre-space FBX data as centimetres after an importer change.
	FTransform DoorRootAtSwingStart;
	FTransform DoorRootAtActionEnd;
	DoorMotionRoot = NAME_None;
	for (FName Candidate : HumanoidRig::ResolveMotionRootCandidates(*Mesh->GetSkeletalMeshAsset()))
	{
		if (!GetSequenceComponentTransformAtTime(LoadedDoorActionSequence, Candidate,
				DoorActionSwingStartSeconds, DoorRootAtSwingStart)
			|| !GetSequenceComponentTransformAtTime(LoadedDoorActionSequence, Candidate,
				DoorActionEndSeconds, DoorRootAtActionEnd)) continue;
		if (FVector::DistSquared2D(DoorRootAtSwingStart.GetLocation(), DoorRootAtActionEnd.GetLocation()) < KINDA_SMALL_NUMBER)
			continue;
		DoorMotionRoot = Candidate;
		const FVector SourceRootDelta = DoorRootAtActionEnd.GetLocation()
			- DoorRootAtSwingStart.GetLocation();
		const FVector WorldRootDelta = Mesh->GetComponentTransform()
			.TransformVectorNoScale(SourceRootDelta);
		UE_LOG(LogTemp, Log,
			TEXT("[SimInteraction] door V2 authored root delta component=(%.2f, %.2f, %.2f) world=(%.2f, %.2f, %.2f) swing=[%.2f, %.2f]"),
			SourceRootDelta.X, SourceRootDelta.Y, SourceRootDelta.Z,
			WorldRootDelta.X, WorldRootDelta.Y, WorldRootDelta.Z,
			DoorActionSwingStartSeconds, DoorActionEndSeconds);
		DoorActionRootAtSwingStart = DoorRootAtSwingStart;
		break;
	}
	// One source action owns every door phase.  Holding its pre-reach frame during
	// entry, then driving explicit source times below, avoids both the old
	// idle-to-action seam and frame-rate-dependent animation drift.
	InteractionAnimInstance->SetPosition(DoorActionCurrentSeconds, false);
	InteractionAnimInstance->SetPlaying(false);
	bDoorSwingAnimationStarted = true;
	// V2 keeps the SMPL-X bind pelvis near component origin while the incoming
	// locomotion pose is ground-aligned. Preserve that static component-space
	// difference before the first wrist measurement. This calibrates placement
	// only; CharacterMovement and the door-follow code still own all translation.
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	if (bHasEntryPelvis)
	{
		const FVector AnimatedPelvisComponent = Mesh->GetBoneLocation(Pelvis, EBoneSpaces::ComponentSpace);
		const FVector PelvisCompensation = EntryPelvisComponent
			- AnimatedPelvisComponent;
		const FVector ParentSpaceCompensation = InitialMeshRelativeRotation
			.RotateVector(PelvisCompensation);
		DoorActionMeshRelativeLocation = InitialMeshRelativeLocation
			+ ParentSpaceCompensation;
		Mesh->SetRelativeLocation(DoorActionMeshRelativeLocation);
		Mesh->RefreshBoneTransforms();
		UE_LOG(LogTemp, Log,
			TEXT("[SimInteraction] door V2 static pelvis compensation component=(%.2f, %.2f, %.2f) parent=(%.2f, %.2f, %.2f)"),
			PelvisCompensation.X, PelvisCompensation.Y, PelvisCompensation.Z,
			ParentSpaceCompensation.X, ParentSpaceCompensation.Y,
			ParentSpaceCompensation.Z);
	}
	// Navigation preserves the incoming pelvis in world space when it takes over
	// an arbitrary previous pose.  That is correct for a seamless walk, but it can
	// leave the mesh root a few centimetres above or below its canonical grounded
	// height.  The inward pull source action inherits that offset: all joints move
	// together, the feet float, and a physically rigid arm can miss the handle.
	// Align the door reach clip against the sole points at its authored reach.
	const USkeletalMesh* DoorMeshAsset = Mesh->GetSkeletalMeshAsset();
	if (bPullDoor && DoorMeshAsset)
	{
		float GroundWorldZ = Owner->GetActorLocation().Z;
		if (const ACharacter* Character = Cast<ACharacter>(Owner))
		{
			if (const UCapsuleComponent* Capsule = Character->GetCapsuleComponent())
			{
				GroundWorldZ -= Capsule->GetScaledCapsuleHalfHeight();
			}
		}
		const FTransform MeshToWorld = Mesh->GetComponentTransform();
		TOptional<double> MinimumSoleZ;
		for (const bool bLeft : {true, false})
		{
			const auto Leg = HumanoidRig::ResolveLeg(*DoorMeshAsset, bLeft);
			const auto Sole = HumanoidRig::ResolveSolePoint(*DoorMeshAsset, bLeft, Leg);
			FTransform Ankle;
			if (Sole && GetSequenceComponentTransformAtTime(
				DoorActionSequence, Leg.Ankle, DoorActionReachStartSeconds, Ankle))
			{
				const double SoleZ = MeshToWorld.TransformPosition(Ankle.TransformPosition(*Sole)).Z;
				MinimumSoleZ = MinimumSoleZ ? FMath::Min(*MinimumSoleZ, SoleZ) : SoleZ;
			}
		}
		if (MinimumSoleZ)
			DoorGroundAlignmentOffsetCm = FMath::Clamp(float(GroundWorldZ - *MinimumSoleZ), -8.0f, 8.0f);
	}
	InteractionAnimInstance->SetConstrainRealBoneLengths(true);
	InteractionAnimInstance->SetTaskStableArmBasis(true);
	InteractionAnimInstance->SetInteractionHandMask(false, false);
	InteractionAnimInstance->RequestPoseBlendFromSnapshot(EntryPoseSnapshot, 0.45f);
	// The anim-instance swap otherwise exposes its uninitialized/reference pose
	// for one rendered frame before the snapshot blend is evaluated. Prime the
	// new proxy immediately, as the kick path already does, so entry is
	// continuous on the very first door-interaction frame.
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	const FName PassiveWrist = bDoorRightHand ? LeftWrist : RightWrist;
	DoorPassiveWristTargetWorld = Mesh->GetBoneLocation(
		PassiveWrist, EBoneSpaces::WorldSpace);
	FVector& ActiveFingerAxis = bDoorRightHand
		? RightFingerAxisInWrist : LeftFingerAxisInWrist;
	FVector& ActivePalmAxis = bDoorRightHand
		? RightPalmAxisInWrist : LeftPalmAxisInWrist;
	DoorKnuckles = ResolveKnuckles(*Mesh, !bDoorRightHand);
	DoorPalmCenterLocal = FVector::ZeroVector;
	const bool bHasHandFrame = DoorKnuckles.Num() >= 2
		? BuildHandReferenceFrame(ActiveWrist, !bDoorRightHand, ActiveFingerAxis, ActivePalmAxis, DoorActionSequence)
		: HumanoidRig::ResolveRigidHandAxes(*Mesh->GetSkeletalMeshAsset(), ActiveWrist,
			!bDoorRightHand, ActiveFingerAxis, ActivePalmAxis, &DoorPalmCenterLocal);
	if (!bHasHandFrame)
	{
		Fail(TEXT("Could not calibrate the door-handle hand frame"));
		return false;
	}
	if (ACharacter* Character = Cast<ACharacter>(Owner))
	{
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			PrimaryComponentTick.AddPrerequisite(Movement, Movement->PrimaryComponentTick);
		}
	}
	PrimaryComponentTick.TickGroup = TG_PrePhysics;
	Mesh->PrimaryComponentTick.AddPrerequisite(this, PrimaryComponentTick);
	SetComponentTickEnabled(true);
	UE_LOG(LogTemp, Log, TEXT("[SimInteraction] door handle reach started humanoid=%s door=%s sequence=%s wrist=%s"),
		*Owner->GetName(), *Door->GetName(), *DoorSwingAnimationAsset, *ActiveWrist.ToString());
	return true;
}

void UHumanoidInteractionComponent::BeginDoorBodyFollow(
	const FVector& InitialContactWorld)
{
	ACharacter* Character = Cast<ACharacter>(GetOwner());
	UCharacterMovementComponent* Movement = Character
		? Character->GetCharacterMovement() : nullptr;
	if (!Character || !Movement || bDoorBodyFollowActive) return;

	DoorBodyFollowStartActorLocation = Character->GetActorLocation();
	DoorBodyFollowInitialContactWorld = InitialContactWorld;
	DoorBodyFollowReleaseActorLocation = FVector::ZeroVector;
	bDoorBodyFollowReleaseLocationCaptured = false;
	DoorSavedMaxWalkSpeed = Movement->MaxWalkSpeed;
	DoorSavedMaxAcceleration = Movement->MaxAcceleration;
	bDoorSavedRunPhysicsWithNoController = Movement->bRunPhysicsWithNoController;
	bDoorSavedOrientRotationToMovement = Movement->bOrientRotationToMovement;
	bDoorSavedUseControllerRotationYaw = Character->bUseControllerRotationYaw;

	// The door action owns the pose, while CharacterMovement owns collision-aware
	// translation. Keep facing the leaf so push walks forward and pull walks
	// backward instead of rotating the character to face the short follow path.
	// Pull has to step around a leaf that sweeps toward the leading knee. Give
	// that short authored step ordinary walking headroom; the previous 85 cm/s
	// cap lagged the geometric guard by more than ten centimetres mid swing.
	// The panel sweep can move a leading knee several centimetres between two
	// fixed 30 Hz frames.  Give the collision-aware body follow enough bounded
	// acceleration to clear that envelope before the next panel update; this is
	// still ordinary swept CharacterMovement, not an actor transform override.
	Movement->MaxWalkSpeed = bDoorPull ? 130.0f : 140.0f;
	Movement->MaxAcceleration = bDoorPull ? 1100.0f : 1200.0f;
	Movement->bRunPhysicsWithNoController = true;
	Movement->bOrientRotationToMovement = false;
	Movement->SetMovementMode(MOVE_Walking);
	Movement->Activate(true);
	Character->bUseControllerRotationYaw = false;
	bDoorBodyFollowActive = true;
}

void UHumanoidInteractionComponent::TickDoorBodyFollow(
	const FVector& ContactWorld, const float DeltaTime)
{
	ACharacter* Character = Cast<ACharacter>(GetOwner());
	UCharacterMovementComponent* Movement = Character
		? Character->GetCharacterMovement() : nullptr;
	if (!bDoorBodyFollowActive || !Character || !Movement) return;

	const FVector ContactTravel = ContactWorld - DoorBodyFollowInitialContactWorld;
	const FVector NormalTravel = DoorBodyFollowNormalWorld * FVector::DotProduct(
		ContactTravel, DoorBodyFollowNormalWorld);
	const FVector LateralTravel = ContactTravel - NormalTravel;
	// Pull steps around the latch edge more quickly than the handle itself. Its
	// lateral gain tapers as the leaf nears fully open. The geometric projection
	// below keeps this reach-friendly target on the safe side of the real leaf.
	const float PullArcProgress = FMath::Clamp(
		LateralTravel.Size2D() / 55.0f, 0.0f, 1.0f);
	const float LateralFollowScale = bDoorPull
		? FMath::Lerp(2.00f, 1.15f, PullArcProgress)
		: 0.75f;
	const float NormalFollowScale = bDoorPull ? 0.65f : 1.0f;
	// A rigid SMPL-X arm is about 52 cm long.  Following exactly the handle's
	// normal displacement still leaves the shoulder 4--5 cm outside that reach
	// during the fast middle of the outward Mixamo swing (CharacterMovement also
	// needs a few frames to catch the moving target).  Let a push step slightly
	// farther through the doorway as the normal arc grows.  This remains ordinary
	// swept CharacterMovement, is capped below the measured clearance margin, and
	// avoids stretching either arm segment to fake contact.
	const FVector PushReachAdvance = !bDoorPull && !NormalTravel.IsNearlyZero()
		? NormalTravel.GetSafeNormal2D()
			* FMath::Min(NormalTravel.Size2D() * 0.35f, 12.0f)
		: FVector::ZeroVector;
	FVector DesiredActorLocation = DoorBodyFollowStartActorLocation
		+ NormalTravel * NormalFollowScale
		+ LateralTravel * LateralFollowScale + PushReachAdvance;
	// V2 actions carry their real approach/step-around on ``root``. The
	// animation instance intentionally locks that bone because otherwise it
	// bypasses the character capsule. Reapply exactly the same horizontal
	// trajectory here as a *desired* capsule location. The bounded swept move
	// at the end of this method remains the sole authority on actual motion and
	// collision; this is not a transform override.
	DesiredActorLocation += DoorActionAuthoredRootDeltaWorld;
	DesiredActorLocation += DoorBodyFollowSafetyOffsetWorld;
	if (bDoorPull && bDoorHandleReleased
		&& bDoorBodyFollowReleaseLocationCaptured)
	{
		// The grasp phase follows the handle arc to keep the shoulder in reach.
		// After release the handle curves back through the panel's sweep, so do not
		// continue the handle-follow rule.  The V2 source still contains an authored
		// step around the latch, however.  Express that path from its release frame
		// and apply it as a *desired* swept capsule location.  Freezing at the
		// release position discarded this portion of the action and left inward
		// pulls permanently blocked around thirty degrees.
		DesiredActorLocation = DoorBodyFollowReleaseActorLocation
			+ DoorActionAuthoredRootDeltaWorld
			- DoorActionAuthoredRootAtReleaseDeltaWorld
			+ DoorBodyFollowSafetyOffsetWorld;
	}
	if (const AWalkAnywhereHingedDoor* Door =
		Cast<AWalkAnywhereHingedDoor>(Target))
	{
		const FVector Hinge = Door->GetHingeWorldLocation();
		FVector LeafTangent = FVector::CrossProduct(
			FVector::UpVector, Door->GetLeafForwardVector()).GetSafeNormal2D();
		if (FVector::DotProduct(LeafTangent, ContactWorld - Hinge) < 0.0f)
		{
			LeafTangent *= -1.0f;
		}
		// Predict the rendered core bones at the candidate actor location and
		// project that target onto the safe half-plane of the finite leaf.  The
		// capsule sweep remains owned by CharacterMovement; this guard covers the
		// knees and hips that extend beyond it.
		//
		// A pull releases the handle before the actor steps around the latch edge.
		// Checking only the current leaf made the safe target turn sharply at about
		// 45 degrees, several frames too late for ordinary CharacterMovement.  Once
		// the hand has released, also project against two positions in the next
		// twelve degrees of the known sweep.  This is a short geometric look-ahead,
		// not a teleport: AddMovementInput below still executes the correction at
		// the configured walking speed and keeps the authored foot motion visible.
		const float MinimumBoneLeafClearanceCm = bDoorPull ? 17.0f : 12.0f;
		const float SignedRemainingAngle = DoorTargetOpenAngleDegrees
			- Door->GetSignedOpenAngleDegrees();
		// Push keeps the hand on the moving handle, so wait-free look-ahead is
		// needed to start the lateral step before the finite latch endpoint reaches
		// the leading knee.  The correction is deliberately small and is still
		// executed through CharacterMovement; it does not teleport the actor.
		const float LookAheadDegrees = bDoorPull && bDoorHandleReleased
			? 12.0f : (!bDoorPull ? 20.0f : 0.0f);
		const float SignedLookAheadAngle = LookAheadDegrees > 0.0f
			? FMath::Clamp(SignedRemainingAngle,
				-LookAheadDegrees, LookAheadDegrees) : 0.0f;
		const int32 ProjectionCount = FMath::IsNearlyZero(SignedLookAheadAngle)
			? 1 : 3;
		const FVector CurrentActorLocation = Character->GetActorLocation();
		if (const USkeletalMeshComponent* CharacterMesh = GetMesh())
		{
			// A bone location is only a centre sample.  The previous guard treated
			// that point as the whole body, so a 9--13 cm point gap still allowed a
			// torso or knee volume to overlap the 8 cm thick door leaf.  Keep a small
			// conservative radius for each body region and measure against the finite
			// hinge-to-latch segment, including the panel half-thickness.  The active
			// wrist is deliberately exempt: it is the intentional handle contact.
			const TArray<TPair<FName, float>> DoorBodyBones = {
				TPair<FName, float>(FName(TEXT("pelvis")), 16.0f),
				TPair<FName, float>(FName(TEXT("spine1")), 16.0f),
				TPair<FName, float>(FName(TEXT("spine2")), 15.0f),
				TPair<FName, float>(FName(TEXT("spine3")), 14.0f),
				TPair<FName, float>(FName(TEXT("neck")), 10.0f),
				TPair<FName, float>(FName(TEXT("head")), 11.0f),
				TPair<FName, float>(FName(TEXT("left_hip")), 12.0f),
				TPair<FName, float>(FName(TEXT("right_hip")), 12.0f),
				TPair<FName, float>(FName(TEXT("left_knee")), 10.0f),
				TPair<FName, float>(FName(TEXT("right_knee")), 10.0f),
				TPair<FName, float>(FName(TEXT("left_shoulder")), 9.0f),
				TPair<FName, float>(FName(TEXT("right_shoulder")), 9.0f),
				TPair<FName, float>(FName(TEXT("left_elbow")), 7.0f),
				TPair<FName, float>(FName(TEXT("right_elbow")), 7.0f),
				TPair<FName, float>(FName(TEXT("left_wrist")), 5.0f),
				TPair<FName, float>(FName(TEXT("right_wrist")), 5.0f),
				TPair<FName, float>(FName(TEXT("left_ankle")), 7.0f),
				TPair<FName, float>(FName(TEXT("right_ankle")), 7.0f)};
			const FName ActiveContactWrist = bDoorRightHand
				? RightWrist : LeftWrist;
			constexpr float DoorLeafHalfThicknessCm = 4.0f;
			for (int32 ProjectionIndex = 0;
				ProjectionIndex < ProjectionCount; ++ProjectionIndex)
			{
				const float LookAheadAlpha = ProjectionCount > 1
					? static_cast<float>(ProjectionIndex)
						/ static_cast<float>(ProjectionCount - 1)
					: 0.0f;
				const FVector ProjectedLeafTangent = LeafTangent.RotateAngleAxis(
					SignedLookAheadAngle * LookAheadAlpha, FVector::UpVector)
					.GetSafeNormal2D();
				const FVector ProjectedLeafSpan = ProjectedLeafTangent * 90.0f;
				FVector ProjectedSafeSide = FVector::CrossProduct(
					FVector::UpVector, ProjectedLeafTangent).GetSafeNormal2D();
				if (FVector::DotProduct(ProjectedSafeSide,
					DoorBodyFollowStartActorLocation - Hinge) < 0.0f)
				{
					ProjectedSafeSide *= -1.0f;
				}

				for (const TPair<FName, float>& BodyBone : DoorBodyBones)
				{
					const FName& CoreBone = BodyBone.Key;
					const FName ResolvedBone = ResolveMeshBone(
						CharacterMesh, CoreBone);
					if (ResolvedBone.IsNone()) continue;
					if (ResolvedBone == ActiveContactWrist) continue;
					const FVector BoneOffset = CharacterMesh->GetBoneLocation(
						ResolvedBone, EBoneSpaces::WorldSpace) - CurrentActorLocation;
					const FVector PredictedBone = DesiredActorLocation + BoneOffset;
					const float Along = FMath::Clamp(FVector::DotProduct(
						PredictedBone - Hinge, ProjectedLeafSpan)
						/ FMath::Max(ProjectedLeafSpan.SizeSquared2D(),
							KINDA_SMALL_NUMBER), 0.0f, 1.0f);
					const FVector Closest = Hinge + ProjectedLeafSpan * Along;
					FVector BoneToLeaf = PredictedBone - Closest;
					BoneToLeaf.Z = 0.0f;
					// The radial distance is required for every phase.  A one-sided
					// plane test is insufficient when a knee/hip reaches the latch
					// endpoint, which is exactly where the push clip used to visibly
					// intersect the panel.
					const float RequiredClearance = FMath::Max(
						MinimumBoneLeafClearanceCm,
						BodyBone.Value + DoorLeafHalfThicknessCm);
					const float RadialClearance = BoneToLeaf.Size2D();
					if (RadialClearance < RequiredClearance)
					{
						const FVector RadialDirection = RadialClearance
							> KINDA_SMALL_NUMBER
							? BoneToLeaf / RadialClearance : ProjectedSafeSide;
						DesiredActorLocation += RadialDirection
							* (RequiredClearance - RadialClearance);
					}
				}
			}
		}
	}
	DesiredActorLocation.Z = DoorBodyFollowStartActorLocation.Z;
	FVector FollowError = DesiredActorLocation - Character->GetActorLocation();
	FollowError.Z = 0.0f;
	const float ErrorCm = FollowError.Size2D();
	if (ErrorCm > 0.15f)
	{
		// Move the capsule by a bounded swept delta. Feeding only scaled input made
		// the body follow lag one fixed frame behind the moving panel: the panel
		// could then render through a knee before acceleration caught up. This is
		// still CharacterMovement collision resolution (including sliding), never a
		// SetActorLocation/teleport; half a speed step is used because this method
		// is called before and after the panel update in the same frame.
		const float MaxSweepStepCm = FMath::Max(
			Movement->MaxWalkSpeed * FMath::Max(DeltaTime, 0.0f) * 0.5f,
			0.15f);
		const FVector SweepDelta = FollowError.GetClampedToMaxSize2D(
			MaxSweepStepCm);
		FHitResult SweepHit;
		Movement->SafeMoveUpdatedComponent(
			SweepDelta, Character->GetActorQuat(), true, SweepHit);
	}
	Status.HumanoidSpeedCmPerSecond = Movement->Velocity.Size2D();
	Status.TargetSpeedCmPerSecond = DeltaTime > KINDA_SMALL_NUMBER
		? ErrorCm / DeltaTime : 0.0f;
}

void UHumanoidInteractionComponent::EndDoorBodyFollow()
{
	if (!bDoorBodyFollowActive) return;
	if (ACharacter* Character = Cast<ACharacter>(GetOwner()))
	{
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			Movement->StopMovementImmediately();
			Movement->MaxWalkSpeed = DoorSavedMaxWalkSpeed;
			Movement->MaxAcceleration = DoorSavedMaxAcceleration;
			Movement->bRunPhysicsWithNoController =
				bDoorSavedRunPhysicsWithNoController;
			Movement->bOrientRotationToMovement =
				bDoorSavedOrientRotationToMovement;
		}
		Character->bUseControllerRotationYaw = bDoorSavedUseControllerRotationYaw;
	}
	bDoorBodyFollowActive = false;
}

void UHumanoidInteractionComponent::TickDoorHandleReach(const float DeltaTime)
{
	AWalkAnywhereHingedDoor* Door = Cast<AWalkAnywhereHingedDoor>(Target);
	USkeletalMeshComponent* Mesh = GetMesh();
	AActor* Owner = GetOwner();
	if (!Door || !Mesh || !Owner || !InteractionAnimInstance)
	{
		Fail(TEXT("Door handle reach lost its target, mesh, or animation instance"));
		return;
	}
	ElapsedSeconds += DeltaTime;
	const float SafeDelta = FMath::Max(DeltaTime, 0.0f);
	// The official Mixamo actions already contain their full torso preparation
	// and weight shift.  The old procedural -12/14 degree offsets were authored
	// for a neutral idle reach; adding them to these clips doubled the bend and
	// produced the visibly wrong pull posture.
	InteractionAnimInstance->SetDoorTorsoLeanDegrees(0.0f);
	InteractionAnimInstance->SetDoorTorsoSideLeanDegrees(0.0f);
	if (DoorInteractionPhase == EDoorInteractionPhase::Align)
	{
		// Navigation delivered the final stance with visible locomotion and a
		// turn-in-place/last approach step.  This short settle only lets the entry
		// pose snapshot take ownership; it must never move the actor.
		constexpr float AlignmentSeconds = 0.50f;
		DoorPhaseElapsedSeconds += SafeDelta;
		const float LinearAlpha = FMath::Clamp(
			DoorPhaseElapsedSeconds / AlignmentSeconds, 0.0f, 1.0f);
		const float GroundingAlpha = FMath::InterpEaseInOut(
			0.0f, 1.0f, LinearAlpha, 2.0f);
		Mesh->SetRelativeLocation(DoorActionMeshRelativeLocation
			+ FVector::UpVector * DoorGroundAlignmentOffsetCm * GroundingAlpha);
		DoorActionCurrentSeconds = DoorActionReachStartSeconds;
		InteractionAnimInstance->SetPosition(DoorActionCurrentSeconds, false);
		InteractionAnimInstance->SetPlaying(false);
		// Prime the selected arm's task pole at zero IK weight while the entry
		// pose settles. Enabling the task for the first time on the Reach frame
		// otherwise changes elbow half-plane before the small IK alpha can blend it.
		const FTransform MeshTransform = Mesh->GetComponentTransform();
		const FVector DoorPalmWorld = bDoorHandleBackSide
			? Door->GetLeafForwardVector() : -Door->GetLeafForwardVector();
		const FVector DoorPalmComponent = MeshTransform
			.InverseTransformVectorNoScale(DoorPalmWorld).GetSafeNormal();
		const FVector UpComponent = MeshTransform
			.InverseTransformVectorNoScale(FVector::UpVector).GetSafeNormal();
		const FVector LeftCurrent = Mesh->GetBoneLocation(
			LeftWrist, EBoneSpaces::ComponentSpace);
		const FVector RightCurrent = Mesh->GetBoneLocation(
			RightWrist, EBoneSpaces::ComponentSpace);
		InteractionAnimInstance->SetInteractionHandMask(
			!bDoorRightHand, bDoorRightHand);
		InteractionAnimInstance->SetInteractionTargets(
			LeftCurrent, RightCurrent,
			bDoorRightHand ? FVector::ForwardVector : DoorPalmComponent,
			bDoorRightHand ? DoorPalmComponent : FVector::ForwardVector,
			UpComponent, LeftFingerAxisInWrist, RightFingerAxisInWrist,
			LeftPalmAxisInWrist, RightPalmAxisInWrist,
			0.0f, 1.0f, 1.0f, true,
			!bDoorRightHand && bDoorUseHandle ? 1.0f : 0.0f,
			bDoorRightHand && bDoorUseHandle ? 1.0f : 0.0f,
			false, false, true);
		Status.Phase = TEXT("settling_at_door");
		Status.RightHandErrorCm = 0.0f;
		Status.LeftHandErrorCm = 0.0f;
		Status.DoorHandlePressAlpha = Door->GetHandlePressAlpha();
		Status.DoorOpenAngleDegrees = Door->GetOpenAngleDegrees();
		Status.AnimationTimeSeconds = InteractionAnimInstance->GetCurrentTime();
		Status.AnimationPhase = LinearAlpha;
		if (LinearAlpha >= 1.0f)
		{
			DoorInteractionPhase = EDoorInteractionPhase::Reach;
			DoorPhaseElapsedSeconds = 0.0f;
			Status.ContactStableFrames = 0;
		}
		return;
	}
	// Once navigation has delivered the stance, the reach, preload and leaf
	// operation remain planted. Never correct the actor transform here: a stance
	// mismatch must be solved by the preceding locomotion task, not foot sliding.
	if (DoorInteractionPhase == EDoorInteractionPhase::Reach)
	{
		DoorPhaseElapsedSeconds += SafeDelta;
		// Keep the source reach on its validated one-second timing. Stretching the
		// clip sampled its high-curvature elbow region for more frames and made the
		// solver's visible correction larger rather than smoother.
		constexpr float ReachSeconds = 1.0f;
		const float ReachLinear = FMath::Clamp(
			DoorPhaseElapsedSeconds / ReachSeconds, 0.0f, 1.0f);
		// The source clip has a high-curvature wrist frame in the middle of its
		// reach.  Advancing source time linearly can jump across that frame even
		// while the task-space IK alpha is eased.  Use the same monotonic ease for
		// source time so the authored shoulder/elbow motion and IK ownership share
		// one velocity profile.
		const float ReachSourceAlpha = FMath::InterpEaseInOut(
			0.0f, 1.0f, ReachLinear, 2.0f);
		DoorActionCurrentSeconds = FMath::Lerp(
			DoorActionReachStartSeconds, DoorActionContactSeconds,
			ReachSourceAlpha);
		InteractionAnimInstance->SetPosition(DoorActionCurrentSeconds, false);
		InteractionAnimInstance->SetPlaying(false);
	}
	else if (DoorInteractionPhase == EDoorInteractionPhase::Press)
	{
		DoorPhaseElapsedSeconds += SafeDelta;
		// Depress the lever over a readable interval, then hold it fully down
		// before the leaf starts to move. This is a preload, not a tap.
		constexpr float HandlePressSeconds = 0.65f;
		constexpr float HandleHoldSeconds = 0.55f;
		const float LinearAlpha = FMath::Clamp(
			DoorPhaseElapsedSeconds / HandlePressSeconds, 0.0f, 1.0f);
		const float PressAlpha = FMath::InterpEaseInOut(0.0f, 1.0f, LinearAlpha, 2.0f);
		DoorActionCurrentSeconds = FMath::Lerp(
			DoorActionContactSeconds, DoorActionSwingStartSeconds, LinearAlpha);
		InteractionAnimInstance->SetPosition(DoorActionCurrentSeconds, false);
		InteractionAnimInstance->SetPlaying(false);
		Door->SetHandlePressAlpha(bDoorUseHandle ? PressAlpha : 0.0f);
		if (DoorPhaseElapsedSeconds >= HandlePressSeconds + HandleHoldSeconds)
		{
			DoorInteractionPhase = EDoorInteractionPhase::Push;
			DoorPhaseElapsedSeconds = 0.0f;
			BeginDoorBodyFollow(bDoorUseHandle
				? Door->GetHandleWorldLocation(bDoorHandleBackSide)
				: Door->GetPushContactWorldLocation(bDoorHandleBackSide));
		}
	}
	else if (DoorInteractionPhase == EDoorInteractionPhase::Push)
	{
		DoorPhaseElapsedSeconds += SafeDelta;
		// The pull clip contains a wider step-around arc than the outward push.
		// Preserve that authored timing instead of compressing both actions into
		// the old generic 2.4-second procedural gesture.
		// The inward source crosses the leading knee's leaf-sweep window while
		// stepping around the latch. Preserve its source-time/door-angle mapping,
		// but give CharacterMovement enough real frames to execute that collision-
		// aware step without either racing the legs or clipping the panel.
		const float DoorSwingSeconds = bDoorPull ? 4.60f : 2.80f;
		const float LinearAlpha = FMath::Clamp(
			DoorPhaseElapsedSeconds / DoorSwingSeconds, 0.0f, 1.0f);
		const float PreviousDoorActionSeconds = DoorActionCurrentSeconds;
		// Close reuses the same V2 clip in the reverse source-time direction from
		// its settled handle-contact frame. This preserves the fitted, non-jittering
		// SMPL-X bone tracks and makes the capsule consume the inverse authored root
		// trajectory, rather than playing an unrelated forward-open gesture while
		// the leaf closes.
		DoorActionCurrentSeconds = bDoorClosing
			? FMath::Lerp(DoorActionSwingStartSeconds,
				DoorActionReachStartSeconds, LinearAlpha)
			: FMath::Lerp(DoorActionSwingStartSeconds,
				DoorActionEndSeconds, LinearAlpha);
		InteractionAnimInstance->SetPosition(DoorActionCurrentSeconds, false);
		InteractionAnimInstance->SetPlaying(false);
		if (DoorActionSequence)
		{
			FTransform CurrentRoot;
			if (GetSequenceComponentTransformAtTime(DoorActionSequence,
				DoorMotionRoot, DoorActionCurrentSeconds, CurrentRoot))
			{
				DoorActionAuthoredRootDeltaWorld = Mesh->GetComponentTransform()
					.TransformVectorNoScale(CurrentRoot.GetLocation()
						- DoorActionRootAtSwingStart.GetLocation());
				DoorActionAuthoredRootDeltaWorld.Z = 0.0f;
			}
		}
		const float DoorMotionAlpha = FMath::InterpEaseInOut(
			0.0f, 1.0f, LinearAlpha, 2.0f);
		if (!bDoorClosing && bDoorPull
			&& DoorActionCurrentSeconds >= DoorActionReleaseSeconds)
		{
			if (!bDoorHandleReleased)
			{
				DoorBodyFollowReleaseActorLocation = Owner->GetActorLocation();
				DoorActionAuthoredRootAtReleaseDeltaWorld =
					DoorActionAuthoredRootDeltaWorld;
				bDoorBodyFollowReleaseLocationCaptured = true;
				if (ACharacter* Character = Cast<ACharacter>(Owner))
				{
					if (UCharacterMovementComponent* Movement =
						Character->GetCharacterMovement())
					{
						Movement->StopMovementImmediately();
					}
				}
			}
			bDoorHandleReleased = true;
		}
		Door->SetHandlePressAlpha(bDoorUseHandle ? 1.0f : 0.0f);
		if (bDoorHandleReleased)
		{
			// Release the mechanical lever with the same ease used by the hand IK.
			// Snapping 28 degrees to zero moved the live handle target by 5.6 cm
			// in one frame and produced the final visible forearm twitch.
			constexpr float DoorReleaseFadeSeconds = 0.75f;
			const float ReleaseLinear = FMath::Clamp(
				(DoorActionCurrentSeconds - DoorActionReleaseSeconds)
					/ DoorReleaseFadeSeconds,
				0.0f, 1.0f);
			const float ReleaseAlpha = FMath::InterpEaseInOut(
				0.0f, 1.0f, ReleaseLinear, 2.0f);
			Door->SetHandlePressAlpha(1.0f - ReleaseAlpha);
		}
		const float PreviousDoorAngle = Door->GetSignedOpenAngleDegrees();
		// A close starts from the live signed leaf angle captured at handoff;
		// opening still starts from the closed zero angle.  Interpolating the two
		// endpoints prevents a close request from snapping the panel shut on its
		// first interaction frame.
		const float RequestedDoorAngle = FMath::Lerp(
			bDoorClosing ? DoorInitialOpenAngleDegrees : 0.0f,
			DoorTargetOpenAngleDegrees, DoorMotionAlpha);
		// If a released pull had to wait for the leading leg, catch up at a bounded
		// 45 deg/s instead of snapping from the held angle to the time-curve angle.
		const float CandidateDoorAngle = bDoorPull && bDoorHandleReleased
			? PreviousDoorAngle + FMath::Clamp(
				RequestedDoorAngle - PreviousDoorAngle, -1.5f, 1.5f)
			: RequestedDoorAngle;
		// Evaluate the body envelope before advancing the panel.  The authored
		// pose is updated above, so this pre-step lets CharacterMovement clear a
		// knee/torso that moved toward the current leaf during this frame before
		// the leaf sweeps through it.  The post-angle call below remains in place
		// for the new panel orientation; both calls are swept movement input.
		FVector FollowContactWorld = bDoorUseHandle
			? Door->GetHandleWorldLocation(bDoorHandleBackSide)
			: Door->GetPushContactWorldLocation(bDoorHandleBackSide);
		TickDoorBodyFollow(FollowContactWorld, SafeDelta);
		Door->SetOpenAngleDegrees(CandidateDoorAngle);
		FollowContactWorld = bDoorUseHandle
			? Door->GetHandleWorldLocation(bDoorHandleBackSide)
			: Door->GetPushContactWorldLocation(bDoorHandleBackSide);
		if (bDoorBodyFollowActive)
		{
			// Test the actual rendered body envelope against the candidate finite
			// panel before advancing the leaf. This applies to push as well as the
			// released pull; the active wrist is the only intentional contact point.
			const FVector Hinge = Door->GetHingeWorldLocation();
			FVector LeafTangent = FVector::CrossProduct(
				FVector::UpVector, Door->GetLeafForwardVector()).GetSafeNormal2D();
			if (FVector::DotProduct(LeafTangent,
				FollowContactWorld - Hinge) < 0.0f)
			{
				LeafTangent *= -1.0f;
			}
			const FVector LeafSpan = LeafTangent * 90.0f;
			auto ClosestLeafPoint2D = [&Hinge, &LeafSpan](const FVector& Point)
			{
				const float Along = FMath::Clamp(FVector::DotProduct(
					Point - Hinge, LeafSpan)
					/ FMath::Max(LeafSpan.SizeSquared2D(), KINDA_SMALL_NUMBER),
					0.0f, 1.0f);
				return Hinge + LeafSpan * Along;
			};
			auto PointLeafDistance2D = [&ClosestLeafPoint2D](const FVector& Point)
			{
				FVector Offset = Point - ClosestLeafPoint2D(Point);
				Offset.Z = 0.0f;
				return Offset.Size2D();
			};
			// Validate the whole visible body envelope, not only the bone centres.
			// The leaf is an 8 cm-thick box, so each bone's centre must stay at least
			// its conservative body radius plus the panel half-thickness from the
			// finite segment. The active wrist is the intentional handle contact.
			const TArray<TPair<FName, float>> DoorBodyBones = {
				TPair<FName, float>(FName(TEXT("pelvis")), 16.0f),
				TPair<FName, float>(FName(TEXT("spine1")), 16.0f),
				TPair<FName, float>(FName(TEXT("spine2")), 15.0f),
				TPair<FName, float>(FName(TEXT("spine3")), 14.0f),
				TPair<FName, float>(FName(TEXT("neck")), 10.0f),
				TPair<FName, float>(FName(TEXT("head")), 11.0f),
				TPair<FName, float>(FName(TEXT("left_hip")), 12.0f),
				TPair<FName, float>(FName(TEXT("right_hip")), 12.0f),
				TPair<FName, float>(FName(TEXT("left_knee")), 10.0f),
				TPair<FName, float>(FName(TEXT("right_knee")), 10.0f),
				TPair<FName, float>(FName(TEXT("left_shoulder")), 9.0f),
				TPair<FName, float>(FName(TEXT("right_shoulder")), 9.0f),
				TPair<FName, float>(FName(TEXT("left_elbow")), 7.0f),
				TPair<FName, float>(FName(TEXT("right_elbow")), 7.0f),
				TPair<FName, float>(FName(TEXT("left_wrist")), 5.0f),
				TPair<FName, float>(FName(TEXT("right_wrist")), 5.0f),
				TPair<FName, float>(FName(TEXT("left_ankle")), 7.0f),
				TPair<FName, float>(FName(TEXT("right_ankle")), 7.0f)};
			const FName ActiveContactWrist = bDoorRightHand
				? RightWrist : LeftWrist;
			constexpr float DoorLeafHalfThicknessCm = 4.0f;
			float MinimumBodyClearanceCm = PointLeafDistance2D(
				Owner->GetActorLocation());
			bool bBodyEnvelopePenetratesLeaf = false;
			FVector SafetyCorrectionWorld = FVector::ZeroVector;
			float LargestSafetyCorrectionCm = 0.0f;
			for (const TPair<FName, float>& BodyBone : DoorBodyBones)
			{
				const FName ResolvedBone = ResolveMeshBone(
					Mesh, BodyBone.Key);
				if (ResolvedBone.IsNone() || ResolvedBone == ActiveContactWrist) continue;
				const float PointClearance = PointLeafDistance2D(
					Mesh->GetBoneLocation(ResolvedBone,
						EBoneSpaces::WorldSpace));
				MinimumBodyClearanceCm = FMath::Min(
					MinimumBodyClearanceCm, PointClearance);
				const float RequiredClearance = FMath::Max(
					12.0f, BodyBone.Value + DoorLeafHalfThicknessCm);
				if (PointClearance < RequiredClearance)
				{
					bBodyEnvelopePenetratesLeaf = true;
					const FVector BoneLocation = Mesh->GetBoneLocation(
						ResolvedBone, EBoneSpaces::WorldSpace);
					FVector BoneToLeaf = BoneLocation
						- ClosestLeafPoint2D(BoneLocation);
					BoneToLeaf.Z = 0.0f;
					const FVector SafetyDirection = BoneToLeaf.Size2D()
						> KINDA_SMALL_NUMBER
						? BoneToLeaf.GetSafeNormal2D()
						: DoorBodyFollowNormalWorld;
					const float RequiredStepCm = RequiredClearance
						- PointClearance + 1.0f;
					if (RequiredStepCm > LargestSafetyCorrectionCm)
					{
						LargestSafetyCorrectionCm = RequiredStepCm;
						SafetyCorrectionWorld = SafetyDirection * RequiredStepCm;
					}
				}
			}
			if (bBodyEnvelopePenetratesLeaf)
			{
				// The current leaf must not advance, but the *candidate* panel tells
				// us exactly how to get the visible body out of its future sweep.
				// Preserve this offset across the rollback below so the next ordinary
				// SafeMoveUpdatedComponent call has a real escape target instead of
				// repeatedly re-evaluating the old, apparently-safe leaf pose.
				DoorBodyFollowSafetyOffsetWorld = (DoorBodyFollowSafetyOffsetWorld
					+ SafetyCorrectionWorld).GetClampedToMaxSize2D(80.0f);
				// Preserve the contact target, but hold both the panel and the authored
				// source frame until CharacterMovement has cleared the body envelope.
				// Reverting only the panel still rendered a new knee pose inside the
				// old panel angle for one frame, which was the visible mesh-through-door
				// artifact reported in the review video.  The phase clock must be held
				// with that source frame as well: otherwise the next unblocked tick
				// catches up all elapsed wall time in one SetPosition call, producing
				// the visible elbow/wrist twitch at the pull-release boundary.
				Door->SetOpenAngleDegrees(PreviousDoorAngle);
				DoorActionCurrentSeconds = PreviousDoorActionSeconds;
				InteractionAnimInstance->SetPosition(
					PreviousDoorActionSeconds, false);
				const float DoorActionDuration = FMath::Max(
					DoorActionEndSeconds - DoorActionSwingStartSeconds,
					KINDA_SMALL_NUMBER);
				const float HeldPhaseAlpha = FMath::Clamp(
					(PreviousDoorActionSeconds - DoorActionSwingStartSeconds)
					/ DoorActionDuration, 0.0f, 1.0f);
				DoorPhaseElapsedSeconds = HeldPhaseAlpha * DoorSwingSeconds;
			}
		}
		TickDoorBodyFollow(FollowContactWorld, SafeDelta);
		if (!bDoorClosing && FMath::Abs(Door->GetOpenAngleDegrees()) >= 62.0f)
		{
			// Once the leaf has cleared the capsule, the movement-driven step may
			// cross the doorway plane. The frame and jamb remain collidable.
			Door->SetLeafBlocksPawn(false);
		}
		if (LinearAlpha >= 1.0f
			&& FMath::Abs(Door->GetSignedOpenAngleDegrees()
				- DoorTargetOpenAngleDegrees) <= 0.5f)
		{
			// Push holds contact until fully open. Pull may already have released
			// after the initial impulse; either way the backend continues from this
			// collision-aware body-follow step with its threshold and exit legs.
			DoorInteractionPhase = EDoorInteractionPhase::Open;
			// The opened leaf must leave the doorway traversable.  Conversely a
			// completed close restores its normal capsule collision only after
			// its final zero-angle pose has been reached.
			Door->SetLeafBlocksPawn(bDoorClosing);
			EndDoorBodyFollow();
			InteractionAnimInstance->SetInteractionHandMask(false, false);
			InteractionAnimInstance->ClearInteractionTargets();
			InteractionAnimInstance->RequestPoseBlend(0.30f);
		}
	}
	if (DoorInteractionPhase == EDoorInteractionPhase::Open)
	{
		InteractionAnimInstance->SetInteractionHandMask(false, false);
		InteractionAnimInstance->ClearInteractionTargets();
		Status.RightHandErrorCm = 0.0f;
		Status.LeftHandErrorCm = 0.0f;
		Status.Phase = bDoorClosing ? TEXT("door_closed") : TEXT("door_open");
		Status.DoorHandlePressAlpha = Door->GetHandlePressAlpha();
		Status.DoorOpenAngleDegrees = Door->GetOpenAngleDegrees();
		Status.AnimationTimeSeconds = InteractionAnimInstance->GetCurrentTime();
		Status.AnimationPhase = FMath::Clamp(ElapsedSeconds / 0.25f, 0.0f, 1.0f);
		return;
	}
	const FVector ContactWorld = bDoorUseHandle
		? Door->GetHandleWorldLocation(bDoorHandleBackSide)
		: Door->GetPushContactWorldLocation(bDoorHandleBackSide);
	const float DoorAngle = FMath::Abs(Door->GetOpenAngleDegrees());
	// CharacterMovement follows the handle's normal travel while this task-space
	// target follows its full hinge arc. That combination keeps the arm reachable
	// without actor-space placement or an early hand release.
	const FVector DoorForward = Door->GetLeafForwardVector();
	const FVector MechanicalPalmDirectionWorld = bDoorHandleBackSide
		? DoorForward : -DoorForward;
	const FName ActiveShoulder = bDoorRightHand ? RightShoulder : LeftShoulder;
	const FName ActiveElbow = bDoorRightHand ? RightElbow : LeftElbow;
	const FName ActiveWrist = bDoorRightHand ? RightWrist : LeftWrist;
	const FVector ShoulderWorld = Mesh->GetBoneLocation(
		ActiveShoulder, EBoneSpaces::WorldSpace);
	const FVector ElbowWorld = Mesh->GetBoneLocation(
		ActiveElbow, EBoneSpaces::WorldSpace);
	const FVector WristWorld = Mesh->GetBoneLocation(
		ActiveWrist, EBoneSpaces::WorldSpace);
	FVector KnuckleCenterWorld = FVector::ZeroVector;
	if (DoorKnuckles.IsEmpty())
		KnuckleCenterWorld = Mesh->GetSocketTransform(ActiveWrist).TransformPosition(DoorPalmCenterLocal);
	else
	{
		for (FName Bone : DoorKnuckles)
			KnuckleCenterWorld += Mesh->GetBoneLocation(Bone, EBoneSpaces::WorldSpace);
		KnuckleCenterWorld /= DoorKnuckles.Num();
	}
	const FVector MeasuredWristToKnucklesWorld = KnuckleCenterWorld - WristWorld;
	FVector WristToKnucklesWorld = MeasuredWristToKnucklesWorld;
	if (bDoorUseHandle && DoorInteractionPhase == EDoorInteractionPhase::Reach)
	{
		// Capture the wrist-to-knuckle offset once when Reach takes ownership of
		// the hand. Re-measuring it after IK has already modified the mesh creates
		// a feedback loop: the solved wrist changes the measured offset, which
		// moves the next-frame target, which changes the forearm pose again. That
		// loop is a skeletal-pose instability, not a render-FPS issue.
		if (!bDoorReachWristOffsetValid)
		{
			DoorReachWristToKnucklesWorld = MeasuredWristToKnucklesWorld;
			bDoorReachWristOffsetValid = true;
		}
		WristToKnucklesWorld = DoorReachWristToKnucklesWorld;
	}
	// The grasp frame follows the actual lever pivot. The operating sweep is
	// only 28 degrees, so this is well away from the SMPL-X wrist's antipodal
	// limit; keeping a world-up finger axis here left the knuckles 8--13 cm
	// above/behind an otherwise correctly tracked handle during the door swing.
	const FVector MechanicalFingerDirectionWorld = bDoorUseHandle
		? Door->GetHandleFingerDirectionWorld(bDoorHandleBackSide)
		: FVector::UpVector;
	FVector PalmDirectionWorld = MechanicalPalmDirectionWorld;
	FVector FingerUpWorld = MechanicalFingerDirectionWorld;
	// The static reach may use evaluated feedback because the handle does not
	// move. Once contact has settled, capture the real wrist-to-knuckle offset
	// in the closed-leaf frame. During opening, rotate that vector with the leaf
	// so the hand remains an actual grasp around the moving handle rather than a
	// static wrist target beside it. This preserves the mesh's real hand anatomy
	// without feeding the already-rotated previous frame back into a target.
	FVector WristTargetWorld = ContactWorld - WristToKnucklesWorld;
	if (bDoorUseHandle && DoorInteractionPhase != EDoorInteractionPhase::Reach)
	{
		if (!bDoorHandleReferenceCaptured)
		{
			// Store the wrist exactly where the authored/limited pose was accepted.
			// The handle does not coincide with a generic knuckle centroid: forcing
			// that coincidence moved the wrist several centimetres on the first
			// Press frame and immediately saturated the forearm and wrist limits.
			DoorHandleReferenceOffsetWorld = WristWorld - ContactWorld;
			DoorHandleReferenceFingerDirectionWorld =
				MechanicalFingerDirectionWorld;
			const FQuat AuthoredWristRotationWorld = Mesh->GetBoneTransform(
				ActiveWrist, ERelativeTransformSpace::RTS_World).GetRotation();
			const FVector& ActiveFingerAxisInWrist = bDoorRightHand
				? RightFingerAxisInWrist : LeftFingerAxisInWrist;
			const FVector& ActivePalmAxisInWrist = bDoorRightHand
				? RightPalmAxisInWrist : LeftPalmAxisInWrist;
			DoorHandleReferenceAuthoredFingerWorld =
				AuthoredWristRotationWorld.RotateVector(
					ActiveFingerAxisInWrist).GetSafeNormal();
			DoorHandleReferenceAuthoredPalmWorld =
				AuthoredWristRotationWorld.RotateVector(
					ActivePalmAxisInWrist).GetSafeNormal();
			DoorHandleReferenceLeafRotationWorld = FQuat(
				FRotationMatrix::MakeFromXZ(
					Door->GetLeafForwardVector().GetSafeNormal(),
					FVector::UpVector));
			bDoorHandleReferenceCaptured = true;
		}
		// A single finger direction cannot recover rotation around that direction.
		// The old code therefore missed most of the leaf yaw and left the wrist
		// about 10 cm beside the handle near 80 degrees. Transport the complete
		// offset through the leaf frame first, then apply the remaining lever
		// depression rotation inside that moving frame.
		const FQuat CurrentLeafRotationWorld = FQuat(
			FRotationMatrix::MakeFromXZ(
				Door->GetLeafForwardVector().GetSafeNormal(),
				FVector::UpVector));
		const FQuat LeafDelta = (CurrentLeafRotationWorld
			* DoorHandleReferenceLeafRotationWorld.Inverse()).GetNormalized();
		const FVector LeafRotatedFinger = LeafDelta.RotateVector(
			DoorHandleReferenceFingerDirectionWorld).GetSafeNormal();
		const FQuat LeverDelta = FQuat::FindBetweenNormals(
			LeafRotatedFinger,
			MechanicalFingerDirectionWorld.GetSafeNormal());
		const FVector TransportedOffset = LeverDelta.RotateVector(
			LeafDelta.RotateVector(DoorHandleReferenceOffsetWorld));
		WristTargetWorld = ContactWorld + TransportedOffset;
		// Preserve the accepted authored grip instead of reconstructing a generic
		// palm frame from the door normal.  The latter demanded forearm/wrist roll
		// that this SMPL-X hierarchy cannot express without violating joint limits.
		FingerUpWorld = LeverDelta.RotateVector(LeafDelta.RotateVector(
			DoorHandleReferenceAuthoredFingerWorld)).GetSafeNormal();
		PalmDirectionWorld = LeverDelta.RotateVector(LeafDelta.RotateVector(
			DoorHandleReferenceAuthoredPalmWorld)).GetSafeNormal();
	}
	// Do not feed the previous frame's knuckle error back into this target.
	// Animation and IK are evaluated after the component tick, so that feedback
	// is one frame late and makes the hand alternate across the lever. The
	// contact-time wrist-to-knuckle vector is already the calibrated anatomical
	// offset; rotating it with the leaf gives a deterministic grasp frame.
	const FTransform ComponentTransform = Mesh->GetComponentTransform();
	const FVector WristTargetComponent = ComponentTransform.InverseTransformPosition(WristTargetWorld);
	const FVector PalmDirectionComponent = ComponentTransform
		.InverseTransformVectorNoScale(PalmDirectionWorld).GetSafeNormal();
	const FVector FingerUpComponent = ComponentTransform
		.InverseTransformVectorNoScale(FingerUpWorld).GetSafeNormal();
	// Reach gradually from the blended entry pose. During the swing the push arm
	// follows the handle/panel through a visible forward impulse, while the pull
	// arm retains the grip until the leaf is beside the body. The rigid solver
	// clamps unreachable requests without changing either anatomical segment.
	// Match the source-time ramp above so IK ownership and action time never
	// switch on different frames.
	constexpr float ReachSeconds = 1.0f;
	float HandIKAlpha = 1.0f;
	float DoorReleaseBlendAlpha = 0.0f;
	if (DoorInteractionPhase == EDoorInteractionPhase::Reach)
	{
		// Keep task-space ownership on the same one-second ramp as the source
		// reach.  A faster handoff over-constrains the arm before the authored
		// shoulder preparation has arrived and increases elbow motion.
		// Take task-space ownership quickly enough to suppress the high-frequency
		// arm artifact in the retargeted source clip, while retaining a short
		// entry ramp so the first contact frame remains continuous.
		constexpr float ReachIKSeconds = ReachSeconds;
		const float ReachLinear = FMath::Clamp(
			DoorPhaseElapsedSeconds / ReachIKSeconds, 0.0f, 1.0f);
		HandIKAlpha = FMath::InterpEaseInOut(0.0f, 1.0f, ReachLinear, 2.0f);
	}
	else if (DoorInteractionPhase == EDoorInteractionPhase::Push)
	{
		// The Mixamo clip supplies the shoulder, elbow, torso and stepping motion,
		// but its invisible source door cannot share this door's exact hinge and
		// handle arc. Keep the contact wrist fully constrained to the real handle;
		// the elbow pole below remains deliberately light so the authored arm shape
		// is retained wherever the end-effector constraint permits it.
		HandIKAlpha = 1.0f;
	}
	if (bDoorHandleReleased)
	{
		// Follow the authored release instead of dropping the arm constraint in
		// one frame. A 0.75-second ease removes the old 22 cm elbow / 29 cm wrist
		// discontinuity while the source clip continues its natural step-around.
		constexpr float DoorReleaseFadeSeconds = 0.75f;
		const float ReleaseLinear = FMath::Clamp(
			(DoorActionCurrentSeconds - DoorActionReleaseSeconds)
				/ DoorReleaseFadeSeconds,
			0.0f, 1.0f);
		DoorReleaseBlendAlpha = FMath::InterpEaseInOut(
			0.0f, 1.0f, ReleaseLinear, 2.0f);
		HandIKAlpha = 1.0f - DoorReleaseBlendAlpha;
	}
	InteractionAnimInstance->SetInteractionReleaseBlend(
		bDoorHandleReleased, DoorReleaseBlendAlpha);
	const bool bHoldPassivePushArm = false;
	const FVector PassiveWristTargetComponent = ComponentTransform
		.InverseTransformPosition(DoorPassiveWristTargetWorld.IsNearlyZero()
			? Mesh->GetBoneLocation(bDoorRightHand ? LeftWrist : RightWrist,
				EBoneSpaces::WorldSpace)
			: DoorPassiveWristTargetWorld);
	InteractionAnimInstance->SetInteractionHandMask(
		!bDoorRightHand || bHoldPassivePushArm,
		bDoorRightHand || bHoldPassivePushArm);
	const FVector LeftTargetComponent = bDoorRightHand
		? PassiveWristTargetComponent
		: WristTargetComponent;
	const FVector RightTargetComponent = bDoorRightHand
		? WristTargetComponent
		: PassiveWristTargetComponent;
	const FVector LeftPalmDirection = bDoorRightHand
		? FVector::ForwardVector : PalmDirectionComponent;
	const FVector RightPalmDirection = bDoorRightHand
		? PalmDirectionComponent : FVector::ForwardVector;
	const float LeftGripCurl = !bDoorRightHand && bDoorUseHandle
		? HandIKAlpha : 0.0f;
	const float RightGripCurl = bDoorRightHand && bDoorUseHandle
		? HandIKAlpha : 0.0f;
	// The official Mixamo door actions already author a plausible grasp frame.
	// Keep wrist position fully constrained to the real handle, but use IK only
	// as a calibration layer for palm orientation. Full replacement makes the
	// wrist absorb both the source-door mismatch and forearm roll, driving swing
	// and twist into their anatomical stops at the same time.
	// Once contact is accepted, its captured anatomical frame is a reachable
	// full-strength target.  The joint limiter's temporal candidate cost keeps
	// the forearm-roll decomposition on one continuous branch as the clip moves.
	const float DoorPalmAlignmentAlpha = HandIKAlpha
		* (bDoorHandleReferenceCaptured ? 1.0f : 0.55f);
	InteractionAnimInstance->SetInteractionTargets(
		LeftTargetComponent, RightTargetComponent,
		LeftPalmDirection, RightPalmDirection,
		FingerUpComponent, LeftFingerAxisInWrist, RightFingerAxisInWrist,
		LeftPalmAxisInWrist, RightPalmAxisInWrist,
		HandIKAlpha, DoorPalmAlignmentAlpha, 1.0f, true,
		LeftGripCurl, RightGripCurl,
		false, false, true);
	InteractionAnimInstance->SetInteractionArmAlphas(
		bDoorRightHand ? 0.0f : HandIKAlpha,
		bDoorRightHand ? HandIKAlpha : 0.0f,
		bDoorRightHand ? 0.0f : DoorPalmAlignmentAlpha,
		bDoorRightHand ? DoorPalmAlignmentAlpha : 0.0f);
	// Keep the active elbow on the exterior, door-facing half-plane.  The
	// validated source grip has its cross-body elbow behind the shoulder; with
	// a left hand on a right-side lever that folds the arm through the torso.
	// Blend the door direction with the anatomical outward vector instead.
	// Use an actor-stable anatomical side instead of the animated shoulder-pair
	// vector.  The latter rotates with the source shrug and fed that motion back
	// into the two-bone solve, which made the pushed arm alternate around the
	// singularity even while the wrist remained stationary on the lever.
	FVector ActiveOutwardWorld = Owner->GetActorRightVector().GetSafeNormal2D()
		* (bDoorRightHand ? 1.0f : -1.0f);
	if (ActiveOutwardWorld.IsNearlyZero()) ActiveOutwardWorld = FVector::RightVector;
	const FVector ExteriorElbowPoleWorld = (
		-PalmDirectionWorld * 0.85f + ActiveOutwardWorld * 0.35f).GetSafeNormal();
	const FVector ExteriorElbowPoleComponent = ComponentTransform
		.InverseTransformVectorNoScale(ExteriorElbowPoleWorld).GetSafeNormal();
	// Keep the elbow half-plane continuous when Press hands control to Push.
	// Dropping this weight at the phase boundary let the two-bone solver choose
	// the opposite bend direction in one frame. The pole only disambiguates the
	// bend; the full-body shoulder/elbow motion still comes from the Mixamo clip.
	// During Reach the rail-grip solver already carries the authored elbow plane
	// forward from the entry pose.  Blending a second, door-normal pole here made
	// that plane fight the source shoulder motion and could select a different
	// two-bone branch for one frame (the hand then jumped even though the target
	// moved less than a centimetre).  Keep the explicit door pole for Press/Push,
	// where it prevents the arm from crossing the leaf, but let Reach use the
	// continuous task-stable basis exclusively.
	// The rail-grip solver already transports the authored elbow plane through
	// Reach -> Press.  A second door-normal blend changes that plane at the
	// phase boundary even when the wrist target is continuous, producing a
	// one-frame elbow/mesh snap.  Keep the explicit pole available for callers,
	// but do not mix it into this door solve.
	const float DoorElbowPoleAlpha = 0.0f;
	InteractionAnimInstance->SetInteractionElbowPoles(
		bDoorRightHand ? FVector::ZeroVector : ExteriorElbowPoleComponent,
		bDoorRightHand ? ExteriorElbowPoleComponent : FVector::ZeroVector,
		bDoorRightHand ? 0.0f : DoorElbowPoleAlpha,
		bDoorRightHand ? DoorElbowPoleAlpha : 0.0f);
	Status.ActionHandTargetWorld = WristTargetWorld;
	// A cylindrical lever passes through the palm between wrist and proximal
	// knuckles. Measuring only the knuckle centroid falsely reports a lost grasp
	// once the wrist frame rotates around the leaf; use the closest point on the
	// visible palm span as the mechanical contact centreline. The SMPL-X hand has
	// finite thickness, so convert that centreline gap to a surface gap using a
	// conservative 2 cm half-thickness instead of claiming the zero-width bone
	// segment itself is the palm surface.
	const FVector PalmContactWorld = FMath::ClosestPointOnSegment(
		ContactWorld, WristWorld, KnuckleCenterWorld);
	constexpr float PalmContactHalfThicknessCm = 2.0f;
	const float ActiveHandErrorCm = HandIKAlpha > 0.05f
		? FMath::Max(0.0f,
			FVector::Distance(PalmContactWorld, ContactWorld)
			- PalmContactHalfThicknessCm)
		: 0.0f;
	if (bDoorRightHand)
	{
		Status.RightHandTargetWorld = WristTargetWorld;
		Status.RightPalmContactWorld = ContactWorld;
		Status.RightHandErrorCm = ActiveHandErrorCm;
		Status.LeftHandErrorCm = 0.0f;
		const FQuat WristRotationWorld = Mesh->GetBoneTransform(
			ActiveWrist, ERelativeTransformSpace::RTS_World).GetRotation();
		Status.RightPalmAngleErrorDegrees = FMath::RadiansToDegrees(FMath::Acos(
			FMath::Clamp(FVector::DotProduct(
				WristRotationWorld.RotateVector(RightPalmAxisInWrist).GetSafeNormal(),
				PalmDirectionWorld.GetSafeNormal()), -1.0f, 1.0f)));
		Status.RightFingerUpAngleErrorDegrees = FMath::RadiansToDegrees(FMath::Acos(
			FMath::Clamp(FVector::DotProduct(
				WristRotationWorld.RotateVector(RightFingerAxisInWrist).GetSafeNormal(),
				FingerUpWorld.GetSafeNormal()), -1.0f, 1.0f)));
	}
	else
	{
		Status.LeftHandTargetWorld = WristTargetWorld;
		Status.LeftPalmContactWorld = ContactWorld;
		Status.LeftHandErrorCm = ActiveHandErrorCm;
		Status.RightHandErrorCm = 0.0f;
		const FQuat WristRotationWorld = Mesh->GetBoneTransform(
			ActiveWrist, ERelativeTransformSpace::RTS_World).GetRotation();
		Status.LeftPalmAngleErrorDegrees = FMath::RadiansToDegrees(FMath::Acos(
			FMath::Clamp(FVector::DotProduct(
				WristRotationWorld.RotateVector(LeftPalmAxisInWrist).GetSafeNormal(),
				PalmDirectionWorld.GetSafeNormal()), -1.0f, 1.0f)));
		Status.LeftFingerUpAngleErrorDegrees = FMath::RadiansToDegrees(FMath::Acos(
			FMath::Clamp(FVector::DotProduct(
				WristRotationWorld.RotateVector(LeftFingerAxisInWrist).GetSafeNormal(),
				FingerUpWorld.GetSafeNormal()), -1.0f, 1.0f)));
	}
	if (DoorInteractionPhase == EDoorInteractionPhase::Reach)
	{
		// Reversing the V2 outward-door clip begins with the palm travelling back
		// from an already-open leaf.  Its fitted wrist/knuckle segment settles
		// about 8 cm from the lever centreline before the Press phase owns the
		// moving mechanical frame.  The old 4.5 cm open-door threshold therefore
		// waited forever despite a continuous, anatomically valid pose.  This is
		// deliberately still tighter than the 9 cm maintained-contact gate used
		// by the acceptance test; opening retains its stricter original entry.
		const float ReachContactToleranceCm = bDoorClosing ? 8.5f : 4.5f;
		Status.ContactStableFrames = HandIKAlpha >= 0.98f
			// The pull stance deliberately clears the leaf sweep. Allow the palm
			// span to capture a nearby lever here; the maintained-contact phases
			// are still held to the stricter four-centimetre validation gate.
			&& ActiveHandErrorCm <= ReachContactToleranceCm
			? Status.ContactStableFrames + 1 : 0;
		if (Status.ContactStableFrames >= 3)
		{
			// Both lever and flat-palm interactions preload the contact before the
			// panel moves.  The no-handle variant simply keeps the hidden lever at
			// zero while using the same planted contact phase.
			DoorInteractionPhase = EDoorInteractionPhase::Press;
			DoorPhaseElapsedSeconds = 0.0f;
			// Freeze the accepted base pose while task-space IK drives the arm.
			// Letting the looping idle continue moves the shoulder after contact,
			// periodically making the same handle unreachable despite a fixed
			// skeleton. The crossing animation explicitly resumes playback later.
			InteractionAnimInstance->SetPlaying(false);
			Status.Phase = bDoorUseHandle
				? TEXT("pressing_handle") : TEXT("pressing_panel");
		}
		else Status.Phase = TEXT("reaching_handle");
	}
	else if (DoorInteractionPhase == EDoorInteractionPhase::Press)
	{
		Status.Phase = bDoorUseHandle
			? TEXT("pressing_handle") : TEXT("pressing_panel");
	}
	else if (DoorInteractionPhase == EDoorInteractionPhase::Push)
	{
		Status.Phase = bDoorHandleReleased
			? TEXT("pulling_door_released")
			: (bDoorPull ? TEXT("pulling_door") : TEXT("pushing_door"));
	}
	else
	{
		Status.Phase = TEXT("door_open");
	}
	Status.DoorHandlePressAlpha = Door->GetHandlePressAlpha();
	Status.DoorOpenAngleDegrees = Door->GetOpenAngleDegrees();
	Status.AnimationTimeSeconds = InteractionAnimInstance->GetCurrentTime();
	Status.AnimationPhase = FMath::Clamp(ElapsedSeconds / 0.25f, 0.0f, 1.0f);
	if (GetWorld())
	{
		DrawDebugSphere(GetWorld(), ContactWorld, 3.0f, 8, FColor::Green, false, 0.0f);
		DrawDebugLine(GetWorld(), ShoulderWorld,
			ElbowWorld,
			FColor::Cyan, false, 0.0f, 0, 1.5f);
		DrawDebugLine(GetWorld(), ElbowWorld,
			WristWorld, FColor::Yellow, false, 0.0f, 0, 1.5f);
	}
}

bool UHumanoidInteractionComponent::LoadCarryAnimation(
	const FString& AssetPath, const bool bLooping)
{
	USkeletalMeshComponent* Mesh = GetMesh();
	UAnimSequence* Sequence = Cast<UAnimSequence>(StaticLoadObject(
		UAnimSequence::StaticClass(), nullptr, *AssetPath));
	if (!Mesh || !InteractionAnimInstance || !Sequence || !Sequence->GetSkeleton()
		|| !Sequence->GetSkeleton()->IsCompatibleMesh(Mesh->GetSkeletalMeshAsset(), true))
	{
		return false;
	}
	InteractionAnimInstance->SetAnimationAsset(Sequence, bLooping, 1.0f);
	InteractionAnimInstance->SetRootMotionMode(ERootMotionMode::IgnoreRootMotion);
	InteractionAnimInstance->SetLockHorizontalTranslation(true);
	const FVector ClipForward = InteractionClipForward(*Mesh->GetSkeletalMeshAsset(), *Sequence);
	const float ClipYaw = ClipForward.IsNearlyZero() ? 0.f
		: FRotator::NormalizeAxis(-InitialMeshRelativeRotation.Yaw - ClipForward.Rotation().Yaw);
	InteractionAnimInstance->SetSourceBasisYawDegrees(ClipYaw);
	InteractionAnimInstance->SetPreserveRootBonesDuringBlend(
		bCarryInteraction && Sequence != CarryWalkSequence.Get());
	InteractionAnimInstance->SetMinimumLoopTimeSeconds(bLooping
		? FMath::Min(1.0f / 30.0f, Sequence->GetPlayLength()) : 0.0f);
	// Carry clips already contain the pelvis height needed to keep their feet on
	// the floor.  Reusing a pelvis compensation measured from a different clip
	// raises the entire mesh when hold_down switches to hold_walk.  Keep the
	// skeletal component on its authored character-relative origin for every
	// carry phase; animation-local pelvis motion remains intact.
	Mesh->SetRelativeLocation(InitialMeshRelativeLocation
		+ FVector::UpVector * CarryGroundAlignmentOffsetCm);
	Mesh->SetRelativeRotation(InitialMeshRelativeRotation);
	InteractionAnimInstance->PlayAnim(bLooping, 1.0f, 0.0f);
	// Asset changes happen in the interaction component before the mesh's normal
	// animation tick.  Evaluate the new asset through the already-primed snapshot
	// blend now, so neither its key zero nor the reference pose can become the
	// rendered pose for one frame between two carry phases.
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	return true;
}

void UHumanoidInteractionComponent::RequestCarryPoseBlend(
	const float DurationSeconds)
{
	if (!InteractionAnimInstance) return;
	FPoseSnapshot VisiblePose;
	if (USkeletalMeshComponent* Mesh = GetMesh())
	{
		Mesh->SnapshotPose(VisiblePose);
	}
	if (VisiblePose.bIsValid)
	{
		InteractionAnimInstance->RequestPoseBlendFromSnapshot(
			VisiblePose, DurationSeconds);
	}
	else
	{
		InteractionAnimInstance->RequestPoseBlend(DurationSeconds);
	}
}

bool UHumanoidInteractionComponent::IsPhysicalCarry() const
{
	return bCarryInteraction
		&& CarrySpec.Mode == EHumanoidInteractionMode::Physical;
}

FTransform UHumanoidInteractionComponent::GetCarryGuideTransform() const
{
	return IsPhysicalCarry() ? CarryGuideTransform
		: (IsValid(Target) ? Target->GetActorTransform() : CarryGuideTransform);
}

FVector UHumanoidInteractionComponent::GetCarryGuideLocation() const
{
	return GetCarryGuideTransform().GetLocation();
}

void UHumanoidInteractionComponent::SetCarryGuideLocation(const FVector& Location)
{
	CarryGuideTransform.SetLocation(Location);
	if (!IsPhysicalCarry() && IsValid(Target))
	{
		Target->SetActorLocation(Location, false, nullptr,
			ETeleportType::TeleportPhysics);
	}
}

void UHumanoidInteractionComponent::SetCarryGuideRotation(const FRotator& Rotation)
{
	CarryGuideTransform.SetRotation(Rotation.Quaternion());
	if (!IsPhysicalCarry() && IsValid(Target))
	{
		Target->SetActorRotation(Rotation, ETeleportType::TeleportPhysics);
	}
}

void UHumanoidInteractionComponent::ApplyPhysicalCarryOrientationDrive()
{
	if (!IsPhysicalCarry() || !Status.bPhysicalGripActive
		|| !LeftGripConstraint || !RightGripConstraint
		|| !IsValid(Target)) return;
	UPrimitiveComponent* Body = Cast<UPrimitiveComponent>(Target->GetRootComponent());
	if (!Body || !Body->IsSimulatingPhysics()) return;
	FQuat Error = CarryGuideTransform.GetRotation()
		* Body->GetComponentQuat().Inverse();
	Error.Normalize();
	if (Error.W < 0.0f)
	{
		Error.X *= -1.0f;
		Error.Y *= -1.0f;
		Error.Z *= -1.0f;
		Error.W *= -1.0f;
	}
	FVector Axis = FVector::UpVector;
	float Angle = 0.0f;
	Error.ToAxisAndAngle(Axis, Angle);
	if (Angle > PI) Angle -= 2.0f * PI;
	const FVector AngularVelocity = Body->GetPhysicsAngularVelocityInRadians();
	const FVector AngularAcceleration = (Axis * Angle * 70.0f
		- AngularVelocity * 16.0f).GetClampedToMaxSize(120.0f);
	Body->AddTorqueInRadians(AngularAcceleration, NAME_None, true);
}

void UHumanoidInteractionComponent::ApplyPhysicalCarryTranslationDrive()
{
	if (!IsPhysicalCarry() || !Status.bPhysicalGripActive
		|| !LeftGripConstraint || !RightGripConstraint
		|| !IsValid(Target)) return;
	UPrimitiveComponent* Body = Cast<UPrimitiveComponent>(Target->GetRootComponent());
	if (!Body || !Body->IsSimulatingPhysics()) return;

	// Chaos constraints keep the prop coupled to the two kinematic wrists, but
	// their projection is deliberately soft. A force-only servo removes the
	// remaining gravity/stretch error without attaching or teleporting the prop;
	// collision, inertia and support contacts remain authoritative.
	const FVector PositionError = CarryGuideTransform.GetLocation()
		- Body->GetComponentLocation();
	const FVector Velocity = Body->GetPhysicsLinearVelocity();
	const FVector GravityCompensation(0.0f, 0.0f, 980.0f);
	const FVector Acceleration = PositionError * 45.0f
		- Velocity * 12.0f + GravityCompensation;
	const float MaxGuideForce = CarrySpec.PhysicalGripMaxForceNewtons
		* 100.0f * 0.5f;
	const FVector Force = (Acceleration * Body->GetMass())
		.GetClampedToMaxSize(MaxGuideForce);
	Body->AddForce(Force, NAME_None, false);
}

bool UHumanoidInteractionComponent::UpdatePhysicalCarryGripStatus()
{
	if (!IsPhysicalCarry() || !LeftGripConstraint || !RightGripConstraint)
	{
		Status.bPhysicalGripActive = false;
		return false;
	}
	FVector LeftLinearForce = FVector::ZeroVector;
	FVector LeftAngularForce = FVector::ZeroVector;
	FVector RightLinearForce = FVector::ZeroVector;
	FVector RightAngularForce = FVector::ZeroVector;
	LeftGripConstraint->GetConstraintForce(LeftLinearForce, LeftAngularForce);
	RightGripConstraint->GetConstraintForce(RightLinearForce, RightAngularForce);
	Status.PhysicalGripForceNewtons =
		(LeftLinearForce.Size() + RightLinearForce.Size()) / 100.0f;
	Status.PhysicalGripGuideErrorCm = IsValid(Target)
		? FVector::Distance(Target->GetActorLocation(), GetCarryGuideLocation())
		: 0.0f;

	const bool bNativeBreak = LeftGripConstraint->IsBroken()
		|| RightGripConstraint->IsBroken();
	const bool bDistanceBreak = Status.PhysicalGripGuideErrorCm
		> CarrySpec.PhysicalGripBreakDistanceCm;
	if (bNativeBreak || bDistanceBreak)
	{
		BreakPhysicalCarryGrip(FString::Printf(
			TEXT("Physical carry grip broke (%s, force %.1f N, guide error %.1f cm)"),
			bNativeBreak ? TEXT("force limit") : TEXT("stretch limit"),
			Status.PhysicalGripForceNewtons,
			Status.PhysicalGripGuideErrorCm));
		return false;
	}
	Status.bPhysicalGripActive = true;
	return true;
}

void UHumanoidInteractionComponent::BreakPhysicalCarryGrip(const FString& Reason)
{
	const float LastForceNewtons = Status.PhysicalGripForceNewtons;
	const float LastGuideErrorCm = Status.PhysicalGripGuideErrorCm;
	if (bCarryNavigationMoveRequested) StopCarryGlobalMove();
	ReleasePhysicalContact();
	// A broken grasp is a drop, not ordinary interaction cleanup. Keep the load
	// simulated with its current momentum instead of restoring its pre-carry
	// kinematic state through RestoreInteractionMode/Fail.
	SavedTargetPhysics.Reset();
	bModeActivated = false;
	Status.bTargetAttached = false;
	Status.bPhysicalGripBroken = true;
	Status.bPhysicalGripActive = false;
	Status.PhysicalGripForceNewtons = LastForceNewtons;
	Status.PhysicalGripGuideErrorCm = LastGuideErrorCm;
	Status.Phase = TEXT("grip_broken");
	if (UPrimitiveComponent* Body = IsValid(Target)
		? Cast<UPrimitiveComponent>(Target->GetRootComponent()) : nullptr)
	{
		Status.bTargetSimulatingPhysics = Body->IsSimulatingPhysics();
		Status.TargetSpeedCmPerSecond =
			Body->GetPhysicsLinearVelocity().Size();
	}
	Fail(Reason);
	Status.Phase = TEXT("grip_broken");
	Status.bPhysicalGripBroken = true;
	Status.bPhysicalGripActive = false;
}

bool UHumanoidInteractionComponent::ConfigureCarryTarget()
{
	USkeletalMeshComponent* Mesh = GetMesh();
	USceneComponent* Root = IsValid(Target) ? Target->GetRootComponent() : nullptr;
	USceneComponent* OwnerRoot = GetOwner() ? GetOwner()->GetRootComponent() : nullptr;
	if (!Mesh || !Root || !OwnerRoot) return false;

	// The two local anchors are shared by both modes. Animation transforms them
	// with the attached prop; Physical transforms them with CarryGuideTransform
	// to obtain kinematic wrist targets while Chaos advances the real prop.
	const FTransform PropTransform = Target->GetActorTransform();
	CarryGuideTransform = PropTransform;
	CarryGuideRotationInOwnerSpace = GetOwner()->GetActorQuat().Inverse()
		* PropTransform.GetRotation();
	FVector AcquiredLeftWrist = Status.LeftHandTargetWorld;
	FVector AcquiredRightWrist = Status.RightHandTargetWorld;
	const bool bCaptureEvaluatedGrip = !IsPhysicalCarry()
		&& CarrySpec.HoldDirection == ECarryHoldDirection::Bottom
		&& InteractionAnimInstance && InteractionAnimInstance->GetCarrySkinContact().bValid;
	if (bCaptureEvaluatedGrip)
	{
		// The acquisition gate accepted the evaluated skin contact. Freeze those
		// actual wrists, including the approach clearance correction, rather than
		// the original planner targets that preceded skin fitting. Otherwise the
		// first lift frame pulls the wrists back through the near box edge.
		AcquiredLeftWrist = Mesh->GetSocketLocation(LeftWrist);
		AcquiredRightWrist = Mesh->GetSocketLocation(RightWrist);
	}
	CarryLeftGripLocalPoint = PropTransform.InverseTransformPosition(AcquiredLeftWrist);
	CarryRightGripLocalPoint = PropTransform.InverseTransformPosition(AcquiredRightWrist);
	CarryLeftContactLocalPoint = PropTransform.InverseTransformPosition(
		Status.LeftPalmContactWorld);
	CarryRightContactLocalPoint = PropTransform.InverseTransformPosition(
		Status.RightPalmContactWorld);
	bCarryGripLocalAnchorsValid = true;

	if (IsPhysicalCarry())
	{
		if (!ConfigurePhysicalMode()
			|| !ConstrainPhysicalCarryGrip(
				Status.LeftHandTargetWorld, Status.RightHandTargetWorld))
		{
			RestoreInteractionMode();
			bCarryGripLocalAnchorsValid = false;
			return false;
		}
		Status.bTargetAttached = false;
		UpdateTargetRuntimeStatus();
		return true;
	}

	SavedTargetParent = Root->GetAttachParent();
	SavedTargetSocket = Root->GetAttachSocketName();
	SavedTargetPhysics.Reset();
	TInlineComponentArray<UPrimitiveComponent*> Primitives;
	Target->GetComponents(Primitives);
	for (UPrimitiveComponent* Primitive : Primitives)
	{
		if (!IsValid(Primitive)) continue;
		FPrimitivePhysicsState& Saved = SavedTargetPhysics.AddDefaulted_GetRef();
		Saved.Primitive = Primitive;
		Saved.CollisionEnabled = Primitive->GetCollisionEnabled();
		Saved.Responses = Primitive->GetCollisionResponseToChannels();
		Saved.ObjectType = Primitive->GetCollisionObjectType();
		Saved.Parent = Primitive->GetAttachParent();
		Saved.Socket = Primitive->GetAttachSocketName();
		Saved.RelativeTransform = Primitive->GetRelativeTransform();
		Saved.bSimulatePhysics = Primitive->IsSimulatingPhysics();
		Saved.MassKg = Primitive->GetMass();
		Saved.bMassOverride = Primitive->BodyInstance.bOverrideMass;
		Primitive->SetMobility(EComponentMobility::Movable);
		Primitive->SetSimulatePhysics(false);
		// The carried actor overlaps the character capsule by design. Disable its
		// collision while attached so the owner's swept locomotion cannot collide
		// with its own load; RestoreInteractionMode reinstates the exact settings.
		Primitive->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	}
	// The skeletal mesh is shifted every frame for foot-ground alignment.
	// Attaching the prop to it shifts the prop *after* task-space placement,
	// occasionally pulling a low carry through a supporting platform.
	if (!Target->AttachToComponent(
		OwnerRoot, FAttachmentTransformRules::KeepWorldTransform, NAME_None))
	{
		SavedTargetPhysics.Reset();
		SavedTargetParent.Reset();
		return false;
	}
	bModeActivated = true;
	Status.bTargetAttached = true;
	if (bCaptureEvaluatedGrip)
	{
		const FTransform MeshTransform = Mesh->GetComponentTransform();
		// Hand ownership changes this tick, before the first lift pose is evaluated.
		InteractionAnimInstance->FreezeEvaluatedBottomGrip(
			MeshTransform.InverseTransformPosition(AcquiredLeftWrist),
			MeshTransform.InverseTransformPosition(AcquiredRightWrist));
	}
	return true;
}

bool UHumanoidInteractionComponent::StartCarryInternal(
	AActor* InTarget, const FCarryInteractionSpec& InSpec)
{
	StopInteraction(false);
	ResolveInteractionRig();
	Status = FHumanoidInteractionStatus();
	Status.Kind = TEXT("carry");
	Status.Phase = TEXT("reach");
	Status.Mode = InSpec.Mode;
	if (!IsValid(InTarget) || InTarget == GetOwner())
	{
		Fail(TEXT("Carry target must be a valid actor distinct from the humanoid"));
		return false;
	}
	if (InSpec.PickupAnimationAsset.IsEmpty() || InSpec.IdleAnimationAsset.IsEmpty()
		|| InSpec.WalkAnimationAsset.IsEmpty() || InSpec.StandOffCm < 0.0f
		|| InSpec.SpeedCmPerSecond < 0.0f || InSpec.DestinationToleranceCm < 0.0f
		|| !FMath::IsFinite(InSpec.PhysicalMassKg) || InSpec.PhysicalMassKg < 0.0f
		|| !FMath::IsFinite(InSpec.PhysicalGripLinearLimitCm)
		|| InSpec.PhysicalGripLinearLimitCm <= 0.0f
		|| !FMath::IsFinite(InSpec.PhysicalGripStiffness)
		|| InSpec.PhysicalGripStiffness <= 0.0f
		|| !FMath::IsFinite(InSpec.PhysicalGripDamping)
		|| InSpec.PhysicalGripDamping <= 0.0f
		|| !FMath::IsFinite(InSpec.PhysicalGripMaxForceNewtons)
		|| InSpec.PhysicalGripMaxForceNewtons <= 0.0f
		|| !FMath::IsFinite(InSpec.PhysicalGripBreakForceNewtons)
		|| InSpec.PhysicalGripBreakForceNewtons <= 0.0f
		|| !FMath::IsFinite(InSpec.PhysicalGripBreakDistanceCm)
		|| InSpec.PhysicalGripBreakDistanceCm <= InSpec.PhysicalGripLinearLimitCm
		|| !FMath::IsFinite(InSpec.WalkAnimationReferenceSpeedCmPerSecond)
		|| InSpec.WalkAnimationReferenceSpeedCmPerSecond < 0.0f
		|| !FMath::IsFinite(InSpec.TurnRateDegreesPerSecond)
		|| InSpec.TurnRateDegreesPerSecond <= 0.0f
		|| !FMath::IsFinite(InSpec.CarryHeightCm)
		|| InSpec.CarryHeightCm < -100.0f || InSpec.CarryHeightCm > 250.0f
		|| !FMath::IsFinite(InSpec.LiftClearanceCm)
		|| InSpec.LiftClearanceCm <= 0.0f
		|| !FMath::IsFinite(InSpec.PickupBodyLoweringCm)
		|| InSpec.PickupBodyLoweringCm < 0.0f
		|| InSpec.PickupBodyLoweringCm > 50.0f
		|| !FMath::IsFinite(InSpec.AdjustDurationSeconds)
		|| InSpec.AdjustDurationSeconds <= 0.0f
		|| InSpec.GripHalfWidthScale <= 0.0f
		|| InSpec.GripHalfWidthScale > 1.0f || InSpec.GripForwardScale < 0.0f
		|| InSpec.GripForwardScale > 1.0f || InSpec.GripHeightFromBottomCm < 0.0f
		|| InSpec.SideGripHeightFraction < 0.0f
		|| InSpec.SideGripHeightFraction > 1.0f
		|| InSpec.SideContactToleranceCm <= 0.0f
		|| !FMath::IsFinite(InSpec.SidePalmThicknessCm)
		|| InSpec.SidePalmThicknessCm < 0.0f
		|| InSpec.EntryBlendSeconds < 0.0f
		|| InSpec.AnimationVerticalMotionScale < 0.0f
		|| InSpec.AnimationLateralMotionScale < 0.0f
		|| InSpec.MaxAnimationVerticalOffsetCm < 0.0f
		|| InSpec.MaxAnimationLateralOffsetCm < 0.0f
		|| InSpec.ReachDurationSeconds <= 0.0f || InSpec.LiftDurationSeconds <= 0.0f
		|| InSpec.LowerDurationSeconds <= 0.0f || InSpec.ReleaseDurationSeconds <= 0.0f
		|| InSpec.MaxReachScale < 1.0f
		|| InSpec.CarryIKAlpha < 0.0f || InSpec.CarryIKAlpha > 1.0f
		|| InSpec.MinLiftIKAlpha < 0.0f
		|| InSpec.MinLiftIKAlpha > InSpec.CarryIKAlpha
		|| InSpec.LiftIKFullErrorCm <= 0.0f
		|| InSpec.MaxPlacementCrouchAlpha < 0.0f
		|| InSpec.MaxPlacementCrouchAlpha > 1.0f
		|| InSpec.PalmAlignmentAlpha < 0.0f || InSpec.PalmAlignmentAlpha > 1.0f)
	{
		Fail(TEXT("Carry specification has invalid animation, speed, grip, or timing values"));
		return false;
	}
	FString BoneError;
	if (!ValidateArm(LeftShoulder, LeftElbow, LeftWrist, BoneError)
		|| !ValidateArm(RightShoulder, RightElbow, RightWrist, BoneError))
	{
		Fail(BoneError);
		return false;
	}
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Owner || !Mesh)
	{
		Fail(TEXT("Humanoid has no skeletal mesh component"));
		return false;
	}
	if (ACharacter* Character = Cast<ACharacter>(Owner))
	{
		if (AController* Controller = Character->GetController()) Controller->StopMovement();
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			Movement->StopMovementImmediately();
			Movement->bOrientRotationToMovement = false;
		}
	}
	FVector Facing = InTarget->GetActorLocation() - Owner->GetActorLocation();
	Facing.Z = 0.0f;
	CarryEntryStartActorYawDegrees = Owner->GetActorRotation().Yaw;
	Target = InTarget;
	CarrySpec = InSpec;
	CarryTransitionDurationSeconds = InSpec.EntryBlendSeconds;
	if (UAnimActionComponent* AnimationComponent =
		Owner->FindComponentByClass<UAnimActionComponent>())
	{
		CarryTransitionDurationSeconds = AnimationComponent->GetTransitionDuration();
	}
	CarryApproachNoProgressSeconds = 0.0f;
	CarryApproachLastDistance = TNumericLimits<float>::Max();
	CarryApproachProgressLocation = FVector(TNumericLimits<float>::Max());
	CarryContactLossSeconds = 0.0f;
	bCarrySurfaceContactsValid = false;
	bCarryInteraction = true;
	bPullInteraction = false;
	bModeActivated = false;
	CarryPhase = ECarryPhase::Reach;
	bCarryElevatedPlacement = false;
	CarryPhaseElapsedSeconds = 0.0f;
	ElapsedSeconds = 0.0f;
	CarryInitialTargetTransform = InTarget->GetActorTransform();
	CarryGuideTransform = CarryInitialTargetTransform;
	CarryGuideRotationInOwnerSpace = Owner->GetActorQuat().Inverse()
		* CarryGuideTransform.GetRotation();
	const FBox InitialCarryBounds = InTarget->CalculateComponentsBoundingBoxInLocalSpace(true);
	CarryObjectLocalBoundsCenter = InitialCarryBounds.IsValid
		? InitialCarryBounds.GetCenter() : FVector::ZeroVector;
	CarryObjectLocalBoundsExtent = InitialCarryBounds.IsValid
		? InitialCarryBounds.GetExtent() : FVector::ZeroVector;
	CarryDropLocation = InSpec.bUseDestination
		? InSpec.Destination : InTarget->GetActorLocation();
	CarryAdjustmentStartLocation = FVector::ZeroVector;
	CarryAdjustmentGoalLocation = FVector::ZeroVector;
	CarryNavigationGoal = FVector::ZeroVector;
	CarryPhysicalPlacementGoal = FVector::ZeroVector;
	CarryNavigationPathPoints.Reset();
	bCarryNavigationMoveRequested = false;
	bCarryPlacementStanceAdjusting = false;
	bCarryNavigationLiftPending = false;
	bCarryNavigationLiftActive = false;
	CarryNavigationLiftElapsedSeconds = 0.0f;
	bCarryNavigationPlacementLiftActive = false;
	CarryNavigationPlacementLiftElapsedSeconds = 0.0f;
	bCarryTravelPendingAnimationReset = false;
	bCarryPostRoutePoseSettle = false;
	CarryTravelHeightOverrideZ = -TNumericLimits<float>::Max();
	// Keep the object in front of the hands even when the requested destination
	// lies behind the humanoid. Travel direction is supplied by the NavMesh.
	CarryTaskForward = InTarget->GetActorLocation() - Owner->GetActorLocation();
	CarryTaskForward.Z = 0.0f;
	if (!CarryTaskForward.Normalize())
	{
		CarryTaskForward = Owner->GetActorForwardVector().GetSafeNormal2D();
	}
	if (InSpec.bFaceTarget
		&& CarryTransitionDurationSeconds <= KINDA_SMALL_NUMBER)
	{
		FRotator Rotation = Owner->GetActorRotation();
		Rotation.Yaw = CarryTaskForward.Rotation().Yaw;
		Owner->SetActorRotation(Rotation);
	}
	Status.TargetName = InTarget->GetName();
	Status.bUseDestination = InSpec.bUseDestination;
	Status.Destination = InSpec.Destination;
	Status.DestinationRemainingDistanceCm = InSpec.bUseDestination
		? FVector::Dist2D(InTarget->GetActorLocation(), InSpec.Destination) : 0.0f;
	Status.bDestinationReached = false;
	SavedVisibilityBasedAnimTickOption = static_cast<uint8>(Mesh->VisibilityBasedAnimTickOption);
	PreCarryAnimClass = Mesh->GetAnimClass();
	PreCarryAnimationMode = static_cast<uint8>(Mesh->GetAnimationMode());
	bForcedPoseTick = true;
	Mesh->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
	InitialMeshRelativeLocation = Mesh->GetRelativeLocation();
	InitialMeshRelativeRotation = Mesh->GetRelativeRotation();
	AlignInteractionMeshBasis(Mesh, InitialMeshRelativeRotation, InSpec.IdleAnimationAsset);
	CarryGroundAlignmentOffsetCm = 0.0f;
	CarryGroundContactHeightCm = 1.5f;
	bCarryGroundContactHeightInitialized = false;
	CarryObjectShoulderOffset = FVector::ZeroVector;
	bCarryObjectShoulderOffsetInitialized = false;
	CarryPickupSequence = Cast<UAnimSequence>(StaticLoadObject(
		UAnimSequence::StaticClass(), nullptr, *InSpec.PickupAnimationAsset));
	CarryIdleSequence = Cast<UAnimSequence>(StaticLoadObject(
		UAnimSequence::StaticClass(), nullptr, *InSpec.IdleAnimationAsset));
	CarryWalkSequence = Cast<UAnimSequence>(StaticLoadObject(
		UAnimSequence::StaticClass(), nullptr, *InSpec.WalkAnimationAsset));
	bCarryWalkNeedsLoopBlend = NeedsCarryLoopBlend(CarryWalkSequence, *Mesh);
	CarryPlaceSequence = InSpec.PlaceAnimationAsset.IsEmpty() ? nullptr
		: Cast<UAnimSequence>(StaticLoadObject(
			UAnimSequence::StaticClass(), nullptr, *InSpec.PlaceAnimationAsset));
	if (!InSpec.PlaceAnimationAsset.IsEmpty() && !CarryPlaceSequence)
	{
		Fail(TEXT("Carry placement animation is missing"));
		return false;
	}
	for (UAnimSequence* Sequence : {CarryPickupSequence.Get(), CarryIdleSequence.Get(),
		CarryWalkSequence.Get(), CarryPlaceSequence.Get()})
	{
		if (!Sequence) continue;
		if (!Sequence || !Sequence->GetSkeleton()
			|| !Sequence->GetSkeleton()->IsCompatibleMesh(Mesh->GetSkeletalMeshAsset(), true))
		{
			Fail(TEXT("Carry animation is missing or incompatible with the humanoid skeleton"));
			return false;
		}
	}
	FPoseSnapshot EntryPoseSnapshot;
	Mesh->SnapshotPose(EntryPoseSnapshot);
	// Measure the support-foot joint height while the locomotion pose is still
	// visibly grounded.  This captures this mesh's ankle/toe-to-sole offset and
	// avoids assuming that a skeleton joint itself lies on the floor.
	Mesh->RefreshBoneTransforms();
	UpdateCarryGroundAlignment(0.0f, false, true);
	Mesh->SetAnimationMode(EAnimationMode::AnimationBlueprint);
	Mesh->SetAnimInstanceClass(UCarryInteractionAnimInstance::StaticClass());
	InteractionAnimInstance = Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance());
	if (!InteractionAnimInstance || !LoadCarryAnimation(InSpec.IdleAnimationAsset, false))
	{
		Fail(TEXT("Could not create carry animation instance"));
		return false;
	}
	// Carry may blend unrelated source clips and add task-space arm IK. Neither
	// operation is allowed to translate or scale anatomical bones; unreachable
	// contacts remain visible as contact error instead of stretching the body.
	InteractionAnimInstance->SetConstrainRealBoneLengths(true);
	// Start from the upright carry pose. On the next evaluated frame, Reach
	// blends only the body toward hold_down and freezes that blend as soon as
	// the unchanged arm bend can reach the object's lower surface.
	InteractionAnimInstance->SetPosition(0.0f, false);
	InteractionAnimInstance->SetPlaying(false);
	InteractionAnimInstance->RequestPoseBlendFromSnapshot(
		EntryPoseSnapshot, CarryTransitionDurationSeconds);
	// RefreshBoneTransforms alone need not run the new proxy's PreUpdate. Do a
	// zero-time animation update so its first visible evaluation consumes the
	// navigation-pose snapshot, just as NavigateTo does on the reverse edge.
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	UpdateCarryGroundAlignment(0.0f, false);
	CarryReferenceLeftArmSpanCm = FVector::Distance(
		Mesh->GetBoneLocation(LeftShoulder, EBoneSpaces::WorldSpace),
		Mesh->GetBoneLocation(LeftWrist, EBoneSpaces::WorldSpace));
	CarryReferenceRightArmSpanCm = FVector::Distance(
		Mesh->GetBoneLocation(RightShoulder, EBoneSpaces::WorldSpace),
		Mesh->GetBoneLocation(RightWrist, EBoneSpaces::WorldSpace));
	CarryResolvedSideGripHeightCm = -1.0f;
	bCarryDirectVerticalPlacement = false;
	CarryPlacementSettleTargetLocation = FVector::ZeroVector;
	CarryPlacementBodyLoweringCm = 0.0f;
	CarryPlacementBodyLoweringAlpha = 0.0f;
	CarryPlacementBodyLoweringTargetCm = 0.0f;
	bCarryPlacementUsesPickupPose = false;
	bCarryGripLocalAnchorsValid = false;
	CarryLeftContactLocalPoint = FVector::ZeroVector;
	CarryRightContactLocalPoint = FVector::ZeroVector;
	bCarryWalkMotionReferenceInitialized = false;
	CarryWalkPelvisReferenceLocal = FVector::ZeroVector;
	bCarryTravelAnimationSwitchPending = false;
	bCarryLoopBlendArmed = false;
	CarryPreviousAnimationTimeSeconds = 0.0f;
	CarryReachPostureAlpha = 0.0f;
	CarryEntryTransitionRemainingSeconds = CarryTransitionDurationSeconds;
	CarryPlacementPostureTargetAlpha = 0.0f;
	CarryPlacementProgressAlpha = 0.0f;
	const float PickupRelativeHeightCm = CarryInitialTargetTransform.GetLocation().Z
		- GetOwner()->GetActorLocation().Z;
	constexpr float AuthoredUprightCarryHeightCm = 45.0f;
	CarryTravelWalkBlendAlpha = FMath::Clamp(FMath::GetRangePct(
		PickupRelativeHeightCm, AuthoredUprightCarryHeightCm,
		CarrySpec.CarryHeightCm), 0.0f, 1.0f);
	// The first physical lift only clears the support by a few centimetres.
	// Stop the authored pickup at a matching early pose; playing the complete
	// stand-up clip while the box barely moves straightens both arms.
	const float RequiredRiseCm = FMath::Max(25.0f,
		GetCarryAnchorLocation().Z - CarryInitialTargetTransform.GetLocation().Z);
	CarryLiftClipFraction = FMath::Clamp(
		CarrySpec.LiftClearanceCm / RequiredRiseCm, 0.05f, 1.0f);
	CarryReachContactElapsedSeconds = 0.0f;
	CarryReachPoseEvaluationFrames = 0;
	CarryStableContactFrames = 0;
	bCarryReachBlendInitialized = false;
	bCarryLiftExitBlendArmed = false;
	bCarryPlaceBlendArmed = false;
	bCarryReachHeightResolved = false;
	bCarryReleaseZeroPosePresented = false;
	bCarryLowerPosePending = false;
	Status.CarryPostureAlpha = 0.0f;
	Status.bCarryPostureHeightResolved = false;
	PoseOriginCompensation = FVector::ZeroVector;
	if (!BuildHandReferenceFrame(LeftWrist, true,
			LeftFingerAxisInWrist, LeftPalmAxisInWrist)
		|| !BuildHandReferenceFrame(RightWrist, false,
			RightFingerAxisInWrist, RightPalmAxisInWrist))
	{
		Fail(TEXT("Could not calibrate carry hand anatomical frames"));
		return false;
	}
	// A carry contact is on the palm, while arm IK controls the wrist bone.
	// Measure that anatomical offset from this mesh instead of forcing the wrist
	// itself onto the box surface (which previously required a longer forearm).
	const auto MeasurePalmCenterOffset = [Mesh](const FName Wrist, const bool bLeft)
	{
		const FVector WristLocation = Mesh->GetBoneLocation(
			Wrist, EBoneSpaces::WorldSpace);
		FVector KnuckleCenter = FVector::ZeroVector;
		const auto Knuckles = ResolveKnuckles(*Mesh, bLeft);
		for (const FName Knuckle : Knuckles)
		{
			KnuckleCenter += Mesh->GetBoneLocation(Knuckle, EBoneSpaces::WorldSpace);
		}
		// The contact skin continues slightly beyond the knuckle joint centres.
		return !Knuckles.IsEmpty()
			? FVector::Distance(WristLocation, KnuckleCenter / Knuckles.Num()) + 3.0f
			: 3.0f;
	};
	CarryLeftPalmCenterOffsetCm = MeasurePalmCenterOffset(LeftWrist, true);
	CarryRightPalmCenterOffsetCm = MeasurePalmCenterOffset(RightWrist, false);
	if (!IsPhysicalCarry() && CarrySpec.HoldDirection == ECarryHoldDirection::Bottom
		&& !BuildHandVertexCache())
	{
		Fail(TEXT("Bottom carry requires readable hand skin vertices for contact validation"));
		return false;
	}
	// Task-space object motion and hand targets must be written before the mesh
	// evaluates. In particular, lowering the object after the skeletal tick left
	// the visible wrists one frame above the new bottom plane, making the hands
	// pass through the box. Explicitly order the mesh after this component so the
	// current frame's object transform and IK targets are evaluated together.
	PrimaryComponentTick.TickGroup = TG_PrePhysics;
	if (ACharacter* Character = Cast<ACharacter>(Owner))
	{
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			PrimaryComponentTick.AddPrerequisite(
				Movement, Movement->PrimaryComponentTick);
		}
	}
	Mesh->PrimaryComponentTick.AddPrerequisite(this, PrimaryComponentTick);
	Status.State = EHumanoidInteractionState::Active;
	Status.Error.Reset();
	SetComponentTickEnabled(true);
	UE_LOG(LogTemp, Log,
		TEXT("[SimInteraction] carry started humanoid=%s target=%s anim_instance=%s"),
		*Owner->GetName(), *InTarget->GetName(), *UCarryInteractionAnimInstance::StaticClass()->GetName());
	return true;
}

bool UHumanoidInteractionComponent::StartLinearInteraction(
	AActor* InTarget, const FPushInteractionSpec& InSpec, const bool bInPull)
{
	StopInteraction(false);
	ResolveInteractionRig();
	Status = FHumanoidInteractionStatus();
	Status.Kind = bInPull ? TEXT("pull") : TEXT("push");
	Status.Mode = InSpec.Mode;
	if (!IsValid(InTarget) || InTarget == GetOwner())
	{
		Fail(TEXT("Push target must be a valid actor distinct from the humanoid"));
		return false;
	}
	FVector PushDirection = InSpec.bUseDestination
		? InSpec.Destination - InTarget->GetActorLocation()
		: InSpec.PushDirection;
	PushDirection.Z = 0.0f;
	if (InSpec.AnimationAsset.IsEmpty() || InSpec.StopAnimationAsset.IsEmpty()
		|| InSpec.MaxReachScale < 1.0f
		|| InSpec.BlendInSeconds < 0.0f || InSpec.SurfaceClearanceCm < 0.0f
		|| InSpec.HandSurfacePaddingCm < 0.0f
		|| InSpec.PalmAlignmentAlpha < 0.0f || InSpec.PalmAlignmentAlpha > 1.0f
		|| (InSpec.ContactHeightCm < 0.0f
			&& !FMath::IsNearlyEqual(InSpec.ContactHeightCm, -1.0f))
		|| InSpec.StandOffCm < 0.0f || InSpec.PhysicalForce < 0.0f
		|| InSpec.InteractionSpeedCmPerSecond < 0.0f
		|| InSpec.AnimationReferenceSpeedCmPerSecond < 0.0f
		|| InSpec.MinAnimationPlayRate <= 0.0f
		|| InSpec.MaxAnimationPlayRate < InSpec.MinAnimationPlayRate
		|| InSpec.PhysicalMassKg < 0.0f
		|| InSpec.DestinationToleranceCm < 0.0f
		|| !PushDirection.Normalize())
	{
		Fail(TEXT("Push specification has invalid animation, direction, reach, blend, clearance, or stand-off values"));
		return false;
	}
	FString BoneError;
	if (!ValidateArm(LeftShoulder, LeftElbow, LeftWrist, BoneError)
		|| !ValidateArm(RightShoulder, RightElbow, RightWrist, BoneError))
	{
		Fail(BoneError);
		return false;
	}

	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Owner || !Mesh)
	{
		Fail(TEXT("Humanoid has no skeletal mesh component"));
		return false;
	}
	// Interaction activation owns both translation and facing. Cancel any
	// outstanding AI/path-following request here, where the state transition
	// occurs, instead of relying on a later Python status poll to notice it.
	if (ACharacter* Character = Cast<ACharacter>(Owner))
	{
		if (AController* Controller = Character->GetController())
		{
			Controller->StopMovement();
		}
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			Movement->StopMovementImmediately();
			Movement->bOrientRotationToMovement = false;
		}
	}
	InitialActorRotation = Owner->GetActorRotation();
	TargetActorRotation = InitialActorRotation;
	// The final navigation segment may be diagonal even when the interaction
	// travels straight into the target. Align the actor with the push direction,
	// or back toward the target for pull, over the normal entry blend. The SMPL
	// mesh's fixed -90-degree relative yaw is already part of its component
	// transform and must not be applied again here.
	if (InSpec.bFaceTarget)
	{
		TargetActorRotation.Yaw = (bInPull ? -PushDirection : PushDirection)
			.Rotation().Yaw;
	}

	Target = InTarget;
	PushSpec = InSpec;
	PushSpec.PushDirection = PushDirection;
	bPullInteraction = bInPull;
	bInteractionContactReady = false;
	bLeftPullGripAnchored = false;
	bRightPullGripAnchored = false;
	Status.bUseDestination = InSpec.bUseDestination;
	Status.Destination = InSpec.Destination;
	Status.DestinationRemainingDistanceCm = InSpec.bUseDestination
		? FVector::Dist2D(InTarget->GetActorLocation(), InSpec.Destination) : 0.0f;
	Status.bDestinationReached = InSpec.bUseDestination
		&& Status.DestinationRemainingDistanceCm <= InSpec.DestinationToleranceCm;
	PushCycleStartDistanceCm.Reset();
	Status.RequestedContactHeightCm = InSpec.ContactHeightCm;
	if (InSpec.ContactHeightCm >= 0.0f)
	{
		const FBox TargetBounds = InTarget->GetComponentsBoundingBox(true);
		if (!TargetBounds.IsValid
			|| InSpec.ContactHeightCm > TargetBounds.GetSize().Z + KINDA_SMALL_NUMBER)
		{
			Fail(FString::Printf(
				TEXT("Push contact height %.2f cm is outside target collision height %.2f cm"),
				InSpec.ContactHeightCm,
				TargetBounds.IsValid ? TargetBounds.GetSize().Z : 0.0f));
			return false;
		}
	}
	bModeActivated = false;
	SavedVisibilityBasedAnimTickOption =
		static_cast<uint8>(Mesh->VisibilityBasedAnimTickOption);
	bForcedPoseTick = true;
	Mesh->VisibilityBasedAnimTickOption =
		EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
	ActorAnchor = Owner->GetActorLocation();
	InitialMeshRelativeLocation = Mesh->GetRelativeLocation();
	InitialMeshRelativeRotation = Mesh->GetRelativeRotation();
	AlignInteractionMeshBasis(Mesh, InitialMeshRelativeRotation, InSpec.AnimationAsset);
	PoseOriginCompensation = FVector::ZeroVector;
	PoseYawCompensation = 0.0f;
	const FName Pelvis = ResolveMeshBone(Mesh, TEXT("pelvis"));
	if (Pelvis.IsNone())
	{
		Fail(TEXT("Interaction requires a pelvis binding on the humanoid mesh"));
		return false;
	}
	const FTransform InitialPelvis = Mesh->GetBoneTransform(Pelvis, ERelativeTransformSpace::RTS_Component);
	ElapsedSeconds = 0.0f;
	Status.TargetName = InTarget->GetName();

	UAnimSequence* Sequence = Cast<UAnimSequence>(StaticLoadObject(
		UAnimSequence::StaticClass(), nullptr, *InSpec.AnimationAsset));
	if (!Sequence || !Sequence->GetSkeleton()
		|| !Sequence->GetSkeleton()->IsCompatibleMesh(Mesh->GetSkeletalMeshAsset(), true))
	{
		Fail(FString::Printf(TEXT("Push animation is missing or incompatible: %s"), *InSpec.AnimationAsset));
		return false;
	}
	UAnimSequence* StopSequence = Cast<UAnimSequence>(StaticLoadObject(
		UAnimSequence::StaticClass(), nullptr, *InSpec.StopAnimationAsset));
	if (!StopSequence || !StopSequence->GetSkeleton()
		|| !StopSequence->GetSkeleton()->IsCompatibleMesh(
			Mesh->GetSkeletalMeshAsset(), true)
		|| StopSequence->GetPlayLength() <= KINDA_SMALL_NUMBER)
	{
		Fail(FString::Printf(
			TEXT("Interaction stop animation is missing or incompatible: %s"),
			*InSpec.StopAnimationAsset));
		return false;
	}
	StopAnimationSequence = StopSequence;
	StopAnimationDurationSeconds = StopSequence->GetPlayLength();
	if (!BuildPushMotionProfile(Sequence, PushMotionProfile))
	{
		if (InSpec.AnimationReferenceSpeedCmPerSecond <= KINDA_SMALL_NUMBER)
		{
			Fail(TEXT("Push animation has no measurable forward pelvis/root motion"));
			return false;
		}
		// A calibrated in-place clip has no spatial curve to sample. Use a linear
		// authored profile at the explicitly supplied reference speed.
		PushMotionProfile.DurationSeconds = Sequence->GetPlayLength();
		PushMotionProfile.AuthoredDirection = FVector::ForwardVector;
		PushMotionProfile.SampleTimes = {0.0f, PushMotionProfile.DurationSeconds};
		PushMotionProfile.TotalTravelCm = InSpec.AnimationReferenceSpeedCmPerSecond
			* PushMotionProfile.DurationSeconds;
		PushMotionProfile.CumulativeTravelCm = {0.0f, PushMotionProfile.TotalTravelCm};
		PushMotionProfile.ReferenceSpeedCmPerSecond =
			InSpec.AnimationReferenceSpeedCmPerSecond;
	}
	Status.AnimationReferenceSpeedCmPerSecond =
		InSpec.AnimationReferenceSpeedCmPerSecond > KINDA_SMALL_NUMBER
		? InSpec.AnimationReferenceSpeedCmPerSecond
		: PushMotionProfile.ReferenceSpeedCmPerSecond;
	if (InSpec.InteractionSpeedCmPerSecond > KINDA_SMALL_NUMBER
		&& Status.AnimationReferenceSpeedCmPerSecond <= KINDA_SMALL_NUMBER)
	{
		Fail(TEXT("Push animation has no measurable pelvis travel; set AnimationReferenceSpeedCmPerSecond explicitly"));
		return false;
	}
	if (InSpec.Mode == EHumanoidInteractionMode::Physical && !ConfigurePhysicalMode())
	{
		Fail(TEXT("Physical interaction requires bilateral hand collision on the active mesh and a simulated target root"));
		return false;
	}
	Status.bUsingSkinnedHandSurface = BuildHandVertexCache();
	Status.LeftHandSurfaceVertexCount = LeftHandVertexIndices.Num();
	Status.RightHandSurfaceVertexCount = RightHandVertexIndices.Num();
	// Preserve the locomotion pose before replacing its AnimInstance. The new
	// interaction player cross-fades from this snapshot for the humanoid-level
	// transition duration carried in BlendInSeconds.
	FPoseSnapshot EntryPoseSnapshot;
	Mesh->SnapshotPose(EntryPoseSnapshot);
	// Read the evaluated entry pose BEFORE replacing the animation instance.
	// InitAnim briefly exposes an unscaled reference pose, not world anatomy.
	bool bAdaptPushPosture = false;
	if (!bInPull)
	{
		const FBox Bounds = InTarget->GetComponentsBoundingBox(true);
		const float ShoulderZ = 0.5f * (Mesh->GetBoneLocation(LeftShoulder).Z
			+ Mesh->GetBoneLocation(RightShoulder).Z);
		const float ContactCeiling = !Bounds.IsValid ? ShoulderZ
			: InSpec.ContactHeightCm >= 0.0f ? Bounds.Min.Z + InSpec.ContactHeightCm
			: FMath::Lerp(Bounds.Min.Z, Bounds.Max.Z, 0.8);
		// Only low contacts need the extra hinge. Applying it to an unrestricted
		// high face during acquisition lowers the next wrist-based surface query
		// again, accidentally ratcheting the contact down before it is latched.
		bAdaptPushPosture = Bounds.IsValid && ContactCeiling < ShoulderZ - 40.0f;
		UE_LOG(LogTemp,Display,TEXT("[PushPostureEntry] enabled=%d shoulder=%.3f ceiling=%.3f"),
			bAdaptPushPosture,ShoulderZ,ContactCeiling);
	}
	Mesh->SetAnimationMode(EAnimationMode::AnimationBlueprint);
	UClass* InteractionAnimClass = bInPull
		? UPullInteractionAnimInstance::StaticClass()
		: UPushInteractionAnimInstance::StaticClass();
	Mesh->SetAnimInstanceClass(InteractionAnimClass);
	InteractionAnimInstance = Cast<UHumanoidInteractionAnimInstance>(
		Mesh->GetAnimInstance());
	if (!InteractionAnimInstance)
	{
		Fail(TEXT("Could not create native interaction animation instance"));
		return false;
	}
	// Preserve the authored time axis. Spatial root-motion deltas are applied to
	// the actor after multiplying by requested speed / authored average speed.
	Status.RootMotionScale = Status.AnimationReferenceSpeedCmPerSecond > KINDA_SMALL_NUMBER
		? InSpec.InteractionSpeedCmPerSecond
			/ Status.AnimationReferenceSpeedCmPerSecond
		: 0.0f;
	Status.AnimationPlayRate = 1.0f;
	Status.HumanoidSpeedCmPerSecond = 0.0f;
	Status.AnimationTimeSeconds = 0.0f;
	Status.AnimationPhase = 0.0f;
	Status.AuthoredPhaseSpeedCmPerSecond =
		PushMotionProfile.VelocityAtTime(0.0f);
	Status.RequestedProfileSpeedCmPerSecond =
		Status.AuthoredPhaseSpeedCmPerSecond * Status.RootMotionScale;
	Status.RequestedTravelCm = 0.0f;
	Status.ActualTravelCm = 0.0f;
	Status.bMovementBlocked = false;
	Status.bAnimationFinished = false;
	PreviousProfileDistanceCm = PushMotionProfile.DistanceAtTime(0.0f);
	PreviousAnimationTimeSeconds = 0.0f;
	bAuthoredPushFinished = false;
	InteractionAnimInstance->SetPushPosture(bAdaptPushPosture);
	InteractionAnimInstance->SetPullPosture(bInPull);
	if (bAdaptPushPosture || bInPull) InteractionAnimInstance->SetConstrainRealBoneLengths(true);
	InteractionAnimInstance->SetAnimationAsset(Sequence, InSpec.bUseDestination, 1.0f);
	InteractionAnimInstance->SetRootMotionMode(ERootMotionMode::IgnoreRootMotion);
	InteractionAnimInstance->SetLockHorizontalTranslation(true);
	// Linear interactions drive world translation explicitly, so root and pelvis
	// are visual pose bones here and must participate in the same cross-fade as
	// the rest of the body. Their target-origin difference is applied below with
	// the same alpha; excluding them makes the pelvis switch on the first frame.
	InteractionAnimInstance->SetPreserveRootBonesDuringBlend(false);
	InteractionAnimInstance->PlayAnim(InSpec.bUseDestination, 1.0f, 0.0f);
	InteractionAnimInstance->RequestPoseBlendFromSnapshot(
		EntryPoseSnapshot, InSpec.BlendInSeconds);
	UE_LOG(LogTemp, Log,
		TEXT("[SimInteraction] pose transition requested duration=%.3fs snapshot_valid=%d bones=%d"),
		InSpec.BlendInSeconds, EntryPoseSnapshot.bIsValid ? 1 : 0,
		EntryPoseSnapshot.LocalTransforms.Num());
	// Sample the target pelvis directly from the sequence. Calling
	// RefreshBoneTransforms here evaluates the new single-node player before its
	// proxy has consumed the entry snapshot. That unblended pose can be rendered
	// for one frame, followed by the real blend starting again at animation time
	// zero. Direct sampling keeps the currently visible locomotion pose intact.
	FTransform AnimatedPelvis;
	if (!GetSequenceComponentTransformAtTime(
		Sequence, Pelvis, 0.0, AnimatedPelvis))
	{
		Fail(TEXT("Could not sample the interaction pelvis at animation time zero"));
		return false;
	}
	const float PelvisHeightDelta = InitialPelvis.GetLocation().Z - AnimatedPelvis.GetLocation().Z;
	PoseOriginCompensation = FVector(0.0f, 0.0f, PelvisHeightDelta);
	// Preserve the owning Actor and mesh heading. Locomotion clips are
	// responsible for facing; interaction activation must not add a second yaw.
	PoseYawCompensation = 0.0f;
	// Keep the visible mesh at the locomotion origin on the activation frame.
	// TickPush applies this compensation with the same eased alpha as the pose
	// and hand IK, so pose and origin cannot switch on different frames.
	Mesh->SetRelativeLocation(InitialMeshRelativeLocation);
	Mesh->SetRelativeRotation(InitialMeshRelativeRotation);
	if (PushSpec.PalmAlignmentAlpha > KINDA_SMALL_NUMBER
		&& (!BuildHandReferenceFrame(LeftWrist, true,
				LeftFingerAxisInWrist, LeftPalmAxisInWrist, Sequence)
			|| !BuildHandReferenceFrame(RightWrist, false,
				RightFingerAxisInWrist, RightPalmAxisInWrist, Sequence)))
	{
		Fail(TEXT("Could not calibrate push hand anatomical frames"));
		return false;
	}
	{
		// SetAnimInstanceClass resets the mesh to its reference pose. Consume the
		// queued entry snapshot before this activation frame can be rendered.
		// Refresh alone does not run PreUpdate; a zero-time tick initializes the
		// proxy without advancing the clip or the transition clock.
		Mesh->TickAnimation(0.0f, false);
		Mesh->RefreshBoneTransforms();
	}
	Mesh->PrimaryComponentTick.AddPrerequisite(this, PrimaryComponentTick);
	Status.State = EHumanoidInteractionState::Active;
	Status.Error.Reset();
	SetComponentTickEnabled(true);
	UE_LOG(LogTemp, Log,
		TEXT("[SimInteraction] %s started humanoid=%s target=%s anim_instance=%s pose_delta=(%.2f, %.2f, %.2f) yaw_delta=%.2f reference_speed=%.2f root_motion_scale=%.3f"),
		bInPull ? TEXT("pull") : TEXT("push"),
		*Owner->GetName(), *InTarget->GetName(), *InteractionAnimClass->GetName(),
		PoseOriginCompensation.X, PoseOriginCompensation.Y,
		PoseOriginCompensation.Z, PoseYawCompensation,
		Status.AnimationReferenceSpeedCmPerSecond, Status.RootMotionScale);
	return true;
}

void UHumanoidInteractionComponent::IgnoreApproachTargetPawnCollision()
{
	RestoreApproachTargetPawnCollision();
	if (!IsValid(Target) || PushSpec.Mode != EHumanoidInteractionMode::Animation) return;
	TInlineComponentArray<UPrimitiveComponent*> Primitives;
	Target->GetComponents(Primitives);
	for (UPrimitiveComponent* Primitive : Primitives)
	{
		if (!IsValid(Primitive)) continue;
		const ECollisionResponse Response = Primitive->GetCollisionResponseToChannel(ECC_Pawn);
		if (Response == ECR_Ignore) continue;
		FApproachPawnResponse& Saved = SavedApproachPawnResponses.AddDefaulted_GetRef();
		Saved.Primitive = Primitive;
		Saved.Response = Response;
		Primitive->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore);
	}
}

void UHumanoidInteractionComponent::RestoreApproachTargetPawnCollision()
{
	for (const FApproachPawnResponse& Saved : SavedApproachPawnResponses)
	{
		if (UPrimitiveComponent* Primitive = Saved.Primitive.Get())
			Primitive->SetCollisionResponseToChannel(ECC_Pawn, Saved.Response);
	}
	SavedApproachPawnResponses.Reset();
}

bool UHumanoidInteractionComponent::BeginStopAnimation()
{
	if (Status.State != EHumanoidInteractionState::Active
		|| PushSpec.Mode != EHumanoidInteractionMode::Animation
		|| !InteractionAnimInstance || !StopAnimationSequence)
	{
		return false;
	}
	// Release the object at its destination, disable contact IK, and let the
	// authored non-looping clip move the hands and body out of the pulling pose.
	FPoseSnapshot PushStopEntryPose;
	const bool bBlendPushPosture = !bPullInteraction && InteractionAnimInstance->IsPushPostureEnabled();
	if (bBlendPushPosture || bPullInteraction)
	{
		if (USkeletalMeshComponent* Mesh = GetMesh()) Mesh->SnapshotPose(PushStopEntryPose);
	}
	RestoreInteractionMode();
	InteractionAnimInstance->ClearInteractionTargets();
	InteractionAnimInstance->SetAnimationAsset(StopAnimationSequence, false, 1.0f);
	InteractionAnimInstance->SetRootMotionMode(ERootMotionMode::IgnoreRootMotion);
	InteractionAnimInstance->SetLockHorizontalTranslation(true);
	InteractionAnimInstance->PlayAnim(false, 1.0f, 0.0f);
	if (PushStopEntryPose.bIsValid)
	{
		// The snapshot already contains the contact compensation. Blend it into
		// the authored release once, without applying that compensation twice.
		InteractionAnimInstance->SetPushPosture(false);
		InteractionAnimInstance->SetPullPosture(false);
		InteractionAnimInstance->RequestPoseBlendFromSnapshot(PushStopEntryPose, PushSpec.BlendInSeconds);
	}
	Status.State = EHumanoidInteractionState::Stopping;
	Status.AnimationTimeSeconds = 0.0f;
	Status.AnimationPhase = 0.0f;
	Status.RequestedProfileSpeedCmPerSecond = 0.0f;
	Status.AuthoredPhaseSpeedCmPerSecond = 0.0f;
	Status.HumanoidSpeedCmPerSecond = 0.0f;
	Status.TargetSpeedCmPerSecond = 0.0f;
	Status.bTargetAttached = false;
	SetComponentTickEnabled(true);
	return true;
}

void UHumanoidInteractionComponent::FinalizeStopAnimation()
{
	PrimaryComponentTick.TickGroup = TG_PrePhysics;
	if (InteractionAnimInstance)
	{
		InteractionAnimInstance->StopAnim();
	}
	if (USkeletalMeshComponent* Mesh = GetMesh())
	{
		Mesh->PrimaryComponentTick.RemovePrerequisite(this, PrimaryComponentTick);
		Mesh->RefreshBoneTransforms();
		if (bForcedPoseTick)
		{
			Mesh->VisibilityBasedAnimTickOption =
				static_cast<EVisibilityBasedAnimTickOption>(SavedVisibilityBasedAnimTickOption);
		}
	}
	bForcedPoseTick = false;
	Status.State = EHumanoidInteractionState::Stopped;
	Status.bAnimationFinished = true;
	Target = nullptr;
	SavedTargetPhysics.Reset();
	bInteractionContactReady = false;
	InteractionAnimInstance = nullptr;
	StopAnimationSequence = nullptr;
	StopAnimationDurationSeconds = 0.0f;
	SetComponentTickEnabled(false);
}

void UHumanoidInteractionComponent::StopInteraction(const bool bPlayStopAnimation)
{
	RestoreApproachTargetPawnCollision();
	if (bCarryNavigationMoveRequested) StopCarryGlobalMove();
	EndDoorBodyFollow();
	if (bPlayStopAnimation && bCarryInteraction
		&& Status.State == EHumanoidInteractionState::Active)
	{
		// A carry release is a synthesized two-hand lowering phase. Keep both
		// grips active until the object has reached its placement transform.
		if (!Status.bDestinationReached)
		{
			CarryDropLocation = IsValid(Target)
				? Target->GetActorLocation() : CarryDropLocation;
			CarryDropLocation.Z = CarryInitialTargetTransform.GetLocation().Z;
		}
		BeginCarryLowering();
		return;
	}
	if (bPlayStopAnimation && BeginStopAnimation())
	{
		return;
	}
	SetComponentTickEnabled(false);
	PrimaryComponentTick.TickGroup = TG_PrePhysics;
	if (ACharacter* Character = Cast<ACharacter>(GetOwner()))
	{
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			PrimaryComponentTick.RemovePrerequisite(
				Movement, Movement->PrimaryComponentTick);
		}
	}
	const bool bWasActive = Status.State == EHumanoidInteractionState::Active;
	const bool bWasApproaching = Status.State == EHumanoidInteractionState::Approaching;
	const bool bWasSettling = Status.State == EHumanoidInteractionState::Settling;
	if (bPressButtonInteraction)
	{
		if (AWalkAnywhereButton* Button = Cast<AWalkAnywhereButton>(Target))
		{
			Button->SetPressAlpha(0.0f);
		}
	}
	bDoorHandleReach = false;
	bKickInteraction = false;
	bBoxingInteraction = false;
	bPressButtonInteraction = false;
	bPressButtonApproachAlignmentActive = false;
	PressButtonApproachAlignmentElapsedSeconds = 0.0f;
	PressButtonApproachAlignmentDurationSeconds = 0.0f;
	KickPhase = EKickPhase::None;
	KickPhaseElapsedSeconds = 0.0f;
	BoxingPhase = EBoxingPhase::None;
	BoxingPhaseElapsedSeconds = 0.0f;
	PressButtonPhase = EPressButtonPhase::None;
	PressButtonPhaseElapsedSeconds = 0.0f;
	PressButtonTransitionSeconds = 0.0f;
	DoorInteractionPhase = EDoorInteractionPhase::None;
	DoorPhaseElapsedSeconds = 0.0f;
	DoorActionReachStartSeconds = 0.0f;
	DoorActionContactSeconds = 0.0f;
	DoorActionSwingStartSeconds = 0.0f;
	DoorActionReleaseSeconds = 0.0f;
	DoorActionEndSeconds = 0.0f;
	DoorActionCurrentSeconds = 0.0f;
	DoorActionAuthoredRootAtReleaseDeltaWorld = FVector::ZeroVector;
	DoorHandleReferenceOffsetWorld = FVector::ZeroVector;
	DoorHandleReferenceFingerDirectionWorld = FVector::UpVector;
	DoorHandleReferenceAuthoredFingerWorld = FVector::UpVector;
	DoorHandleReferenceAuthoredPalmWorld = FVector::ForwardVector;
	DoorHandleReferenceLeafRotationWorld = FQuat::Identity;
	bDoorHandleReferenceCaptured = false;
	bDoorSwingAnimationStarted = false;
	bDoorHandleReleased = false;
	bDoorClosing = false;
	DoorInitialOpenAngleDegrees = 0.0f;
	// Immediate teardown is used when replacing or aborting an interaction.
	if (bWasActive && InteractionAnimInstance)
	{
		InteractionAnimInstance->ClearInteractionTargets();
		InteractionAnimInstance->ClearKickFootTarget();
		InteractionAnimInstance->StopAnim();
	}
	const bool bBeginPhysicalSettling = bWasActive
		&& PushSpec.Mode == EHumanoidInteractionMode::Physical
		&& !SavedTargetPhysics.IsEmpty();
	if (bBeginPhysicalSettling)
	{
		// Stop all authored drive immediately, but keep the target rigid body
		// alive so ground friction and damping can remove its residual velocity.
		ReleasePhysicalContact();
		bPhysicalSettling = true;
		SettlingElapsedSeconds = 0.0f;
	}
	else
	{
		RestoreInteractionMode();
		bPhysicalSettling = false;
	}
	if (USkeletalMeshComponent* Mesh = GetMesh())
	{
		if (bWasActive)
		{
			Mesh->PrimaryComponentTick.RemovePrerequisite(this, PrimaryComponentTick);
			// The pre-interaction AnimBP may have no initialized idle asset after
			// navigation releases it; restoring that class exposes the horizontal
			// SMPL-X reference pose. Retain the now-paused, ground-aligned pose. A
			// later navigation or animation request explicitly replaces this instance.
			Mesh->RefreshBoneTransforms();
		}
		if (!bBeginPhysicalSettling && bForcedPoseTick)
		{
			Mesh->VisibilityBasedAnimTickOption =
				static_cast<EVisibilityBasedAnimTickOption>(SavedVisibilityBasedAnimTickOption);
			bForcedPoseTick = false;
		}
	}
	if (bBeginPhysicalSettling)
	{
		Status.State = EHumanoidInteractionState::Settling;
		UpdateTargetRuntimeStatus();
		SetComponentTickEnabled(true);
	}
	else if (bWasActive || bWasApproaching || bWasSettling)
	{
		Status.State = EHumanoidInteractionState::Stopped;
	}
	InteractionAnimInstance = nullptr;
	StopAnimationSequence = nullptr;
	StopAnimationDurationSeconds = 0.0f;
	bInteractionContactReady = false;
	PoseOriginCompensation = FVector::ZeroVector;
	PoseYawCompensation = 0.0f;
	if (!bBeginPhysicalSettling)
	{
		Target = nullptr;
		SavedTargetPhysics.Reset();
		Status.bTargetAttached = false;
		Status.bTargetSimulatingPhysics = false;
		Status.TargetSpeedCmPerSecond = 0.0f;
	}
}

bool UHumanoidInteractionComponent::FindSurfaceContact(
	const FVector& QueryWorld, FVector& OutPoint, FVector& OutNormal,
	float* OutGripCurlAlpha, const FVector* ShoulderWorld,
	const bool bLeftHand) const
{
	if (!IsValid(Target)) return false;
	if (OutGripCurlAlpha) *OutGripCurlAlpha = 0.0f;
	FVector EffectiveQuery = QueryWorld;
	if (PushSpec.ContactHeightCm >= 0.0f)
	{
		const FBox TargetBounds = Target->GetComponentsBoundingBox(true);
		if (!TargetBounds.IsValid) return false;
		EffectiveQuery.Z = TargetBounds.Min.Z + PushSpec.ContactHeightCm;
	}
	else if (!bPullInteraction)
	{
		// A locomotion-to-push blend can leave the wrists near the box's top
		// edge. Acquiring that pose as a kinematic contact can tip the rigid
		// body instead of translating it. Preserve lower authored contacts,
		// but keep automatic push contacts below the upper fifth in both modes.
		// Explicit heights and pull grips retain their policy.
		const FBox TargetBounds = Target->GetComponentsBoundingBox(true);
		if (!TargetBounds.IsValid) return false;
		constexpr double MaxPushHeightFraction = 0.8;
		EffectiveQuery.Z = FMath::Min(EffectiveQuery.Z,
			FMath::Lerp(TargetBounds.Min.Z, TargetBounds.Max.Z,
				MaxPushHeightFraction));
	}
	float BestDistance = TNumericLimits<float>::Max();
	bool bFound = false;
	TInlineComponentArray<UPrimitiveComponent*> Primitives;
	Target->GetComponents(Primitives);
	const FVector PushDirection = PushSpec.PushDirection.GetSafeNormal2D();
	if (ShoulderWorld && PushSpec.Mode == EHumanoidInteractionMode::Physical && !bPullInteraction)
	{
		// Apply pressure on opposite sides of the load's centreline. Mirroring
		// the actual shoulder offsets preserves each rig's arm spacing.
		const FBox Bounds = Target->GetComponentsBoundingBox(true);
		const FVector Across = FVector::CrossProduct(FVector::UpVector, PushDirection);
		const FVector MidShoulders = (GetMesh()->GetBoneLocation(LeftShoulder)
			+ GetMesh()->GetBoneLocation(RightShoulder)) * 0.5;
		if (Bounds.IsValid)
		{
			const double HalfWidth = FVector::DotProduct(Bounds.GetExtent(), Across.GetAbs());
			const double Lane = FMath::Clamp(FVector::DotProduct(*ShoulderWorld - MidShoulders, Across),
				-HalfWidth, HalfWidth);
			EffectiveQuery += Across * (FVector::DotProduct(Bounds.GetCenter() - EffectiveQuery, Across) + Lane);
		}
	}
	if (!PushDirection.IsNearlyZero() && bPullInteraction)
	{
		// Scan a small vertical band in front of the object. A protruding bar
		// wins over the cabinet face even if the authored wrist begins above it.
		// Flat objects retain their same-height contact because the height term
		// breaks ties in favor of the original wrist level.
		const FCollisionQueryParams QueryParams(
			SCENE_QUERY_STAT(PullHandSurface), true, GetOwner());
		float BestScore = -TNumericLimits<float>::Max();
		UPrimitiveComponent* BestPrimitive = nullptr;
		FHitResult BestHit;
		for (int32 Step = -8; Step <= 8; ++Step)
		{
			const FVector Probe = EffectiveQuery + FVector::UpVector * (Step * 5.0f);
			for (UPrimitiveComponent* Primitive : Primitives)
			{
				if (!IsValid(Primitive) || !Primitive->IsQueryCollisionEnabled()) continue;
				FHitResult Hit;
				if (!Primitive->LineTraceComponent(Hit,
					Probe + PushDirection * 1000.0f,
					Probe - PushDirection * 1000.0f, QueryParams)) continue;
				const bool bGripSized = PullRailFrame(Primitive).bSlender;
				// A cabinet face may win a depth-only search while its rail is
				// directly below the wrist. Prefer a reachable slender grip.
				const float Score = FVector::DotProduct(Hit.ImpactPoint, PushDirection)
					- FMath::Abs(Step) * 0.5f + (bGripSized ? 100.0f : 0.0f);
				if (Score > BestScore)
				{
					BestScore = Score;
					BestPrimitive = Primitive;
					BestHit = Hit;
				}
			}
		}
		if (BestPrimitive)
		{
            const FPullRailFrame Rail=PullRailFrame(BestPrimitive);
            if(Rail.bSlender)
            {
                // Orient the rail axis toward the humanoid's right. Hand labels
                // stay consistent at 90/180 degrees and under negative scale.
                FVector Axis=Rail.Axis;
                const FVector Right=FVector::CrossProduct(FVector::UpVector,-PushDirection).GetSafeNormal();
                if(FVector::DotProduct(Axis,Right)<0)Axis=-Axis;
                const FVector Outward=(PushDirection-Axis*FVector::DotProduct(PushDirection,Axis)).GetSafeNormal();
                if(!Outward.IsNearlyZero())
                {
                    const float Lane=FMath::Clamp(Rail.Long*.40f,8.f,18.f);
                    OutPoint=Rail.Center+Axis*(bLeftHand ? -Lane : Lane)+Outward*Rail.Middle;
                    OutNormal=Outward;
                    if(OutGripCurlAlpha)*OutGripCurlAlpha=FMath::Clamp(4.f/Rail.Middle,.35f,1.f);
                    UE_LOG(LogTemp,Verbose,TEXT("[PullRail] component=%s axis=%s half_length=%.3f half_width=%.3f hand=%s point=%s"),
                        *BestPrimitive->GetName(),*Axis.ToString(),Rail.Long,Rail.Middle,bLeftHand?TEXT("left"):TEXT("right"),*OutPoint.ToString());
                    return true;
                }
            }
			OutPoint = BestHit.ImpactPoint;
			OutNormal = BestHit.ImpactNormal.GetSafeNormal();
			if (OutGripCurlAlpha)
			{
				float MinimumNormalDot = 1.0f;
				bool bCurvedCrossSection = true;
				for (const float Offset : {-2.5f, 2.5f})
				{
					const FVector Probe = OutPoint + FVector::UpVector * Offset;
					FHitResult Sample;
					if (!BestPrimitive->LineTraceComponent(Sample,
						Probe + PushDirection * 1000.0f,
						Probe - PushDirection * 1000.0f, QueryParams))
					{
						bCurvedCrossSection = false;
						break;
					}
					MinimumNormalDot = FMath::Min(MinimumNormalDot,
						FVector::DotProduct(OutNormal,
							Sample.ImpactNormal.GetSafeNormal()));
				}
				*OutGripCurlAlpha = bCurvedCrossSection
					? FMath::Clamp((1.0f - MinimumNormalDot) * 5.0f, 0.0f, 1.0f)
					: 0.0f;
			}
			return true;
		}
	}
	if (!PushDirection.IsNearlyZero() && !bPullInteraction)
	{
		// Push contacts the force-opposing face; pull contacts the travel-side
		// face because the humanoid stands ahead of the target. A nearest-point query becomes
		// ambiguous once the wrist is already inside the target and can select a
		// side or top face instead of the front contact plane.
		const FVector TraceStart = EffectiveQuery
			+ PushDirection * (bPullInteraction ? 1000.0f : -1000.0f);
		const FVector TraceEnd = EffectiveQuery
			+ PushDirection * (bPullInteraction ? -1000.0f : 1000.0f);
		const FVector DesiredOutwardNormal =
			(bPullInteraction ? PushDirection : -PushDirection);
		const FCollisionQueryParams QueryParams(
			SCENE_QUERY_STAT(PushHandSurface), true, GetOwner());
		for (UPrimitiveComponent* Primitive : Primitives)
		{
			if (!IsValid(Primitive) || !Primitive->IsQueryCollisionEnabled()) continue;
			FHitResult Hit;
			if (Primitive->LineTraceComponent(Hit, TraceStart, TraceEnd, QueryParams)
				&& Hit.Distance < BestDistance)
			{
				BestDistance = Hit.Distance;
				OutPoint = Hit.ImpactPoint;
				OutNormal = Hit.ImpactNormal.GetSafeNormal();
				if (FVector::DotProduct(OutNormal, DesiredOutwardNormal) < 0.0f)
				{
					OutNormal *= -1.0f;
				}
				bFound = true;
			}
		}
		if (bFound) return true;
	}
	BestDistance = TNumericLimits<float>::Max();
	for (UPrimitiveComponent* Primitive : Primitives)
	{
		if (!IsValid(Primitive) || !Primitive->IsCollisionEnabled()) continue;
		FVector Point;
		// Query from the required interaction side. A wrist can already be past
		// the object face in an authored pull pose; querying from the wrist would
		// then select the opposite face and make the IK pull through the object.
		const FVector SurfaceProbe = PushDirection.IsNearlyZero()
			? EffectiveQuery
			: EffectiveQuery + (bPullInteraction ? PushDirection : -PushDirection) * 1000.0f;
		const float Distance = Primitive->GetClosestPointOnCollision(SurfaceProbe, Point);
		if (Distance >= 0.0f && Distance < BestDistance)
		{
			BestDistance = Distance;
			OutPoint = Point;
			// Keep the normal tied to the known outside probe. Deriving it from
			// the wrist makes the normal flip as soon as an IK iteration crosses
			// the surface, which then drives the next target through the object.
			OutNormal = (SurfaceProbe - Point).GetSafeNormal();
			bFound = true;
		}
	}
	if (!bFound)
	{
		const FBox Bounds = Target->GetComponentsBoundingBox(true);
		if (!Bounds.IsValid) return false;
		const FVector SurfaceProbe = PushDirection.IsNearlyZero()
			? EffectiveQuery
			: EffectiveQuery + (bPullInteraction ? PushDirection : -PushDirection) * 1000.0f;
		OutPoint = SurfaceProbe.BoundToBox(Bounds.Min, Bounds.Max);
		OutNormal = (SurfaceProbe - OutPoint).GetSafeNormal();
		bFound = true;
	}
	if (OutNormal.IsNearlyZero())
	{
		OutNormal = PushDirection.IsNearlyZero()
			? (GetOwner()->GetActorLocation() - Target->GetActorLocation()).GetSafeNormal()
			: (bPullInteraction ? PushDirection : -PushDirection);
	}
	return bFound;
}

bool UHumanoidInteractionComponent::BuildHandVertexCache()
{
	LeftHandVertexIndices.Reset();
	RightHandVertexIndices.Reset();
	SkinnedVertexPositions.Reset();
	USkeletalMeshComponent* Mesh = GetMesh();
	const USkeletalMesh* SkeletalMesh = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	const FSkeletalMeshRenderData* RenderData = Mesh ? Mesh->GetSkeletalMeshRenderData() : nullptr;
	FSkinWeightVertexBuffer* SkinWeights = Mesh ? Mesh->GetSkinWeightBuffer(0) : nullptr;
	if (!SkeletalMesh || !RenderData || RenderData->LODRenderData.IsEmpty() || !SkinWeights)
	{
		return false;
	}
	TSet<int32> LeftBoneIndices;
	TSet<int32> RightBoneIndices;
	const FReferenceSkeleton& RefSkeleton = SkeletalMesh->GetRefSkeleton();
	auto AddBoneIndices = [&RefSkeleton](const TArray<FName>& Bones, TSet<int32>& OutIndices)
	{
		for (const FName Bone : Bones)
		{
			const int32 Index = RefSkeleton.FindBoneIndex(Bone);
			if (Index != INDEX_NONE) OutIndices.Add(Index);
		}
	};
	AddBoneIndices(LeftHandContactBones, LeftBoneIndices);
	AddBoneIndices(RightHandContactBones, RightBoneIndices);
	LeftBoneIndices.Add(RefSkeleton.FindBoneIndex(LeftWrist));
	RightBoneIndices.Add(RefSkeleton.FindBoneIndex(RightWrist));
	const FSkeletalMeshLODRenderData& LODData = RenderData->LODRenderData[0];
	const int32 MaxInfluences = SkinWeights->GetMaxBoneInfluences();
	for (const FSkelMeshRenderSection& Section : LODData.RenderSections)
	{
		for (uint32 LocalVertex = 0; LocalVertex < Section.NumVertices; ++LocalVertex)
		{
			const int32 VertexIndex = Section.BaseVertexIndex + LocalVertex;
			int32 LeftWeight = 0, RightWeight = 0, TotalWeight = 0;
			for (int32 Influence = 0; Influence < MaxInfluences; ++Influence)
			{
				const int32 Weight = SkinWeights->GetBoneWeight(VertexIndex, Influence);
				if (Weight == 0) continue;
				const int32 BoneMapIndex = SkinWeights->GetBoneIndex(VertexIndex, Influence);
				if (!Section.BoneMap.IsValidIndex(BoneMapIndex)) continue;
				const int32 MeshBoneIndex = Section.BoneMap[BoneMapIndex];
				TotalWeight += Weight;
				if (LeftBoneIndices.Contains(MeshBoneIndex)) LeftWeight += Weight;
				if (RightBoneIndices.Contains(MeshBoneIndex)) RightWeight += Weight;
			}
			if (!TotalWeight) continue;
			// Use the same hand region as the skin-derived physical hulls.
			const int32 MinimumWeight = (bCarryInteraction
				&& CarrySpec.HoldDirection == ECarryHoldDirection::Bottom)
				|| (!bCarryInteraction && PushSpec.Mode == EHumanoidInteractionMode::Physical)
				? (TotalWeight + 1) / 2 : 1;
			if (LeftWeight >= MinimumWeight) LeftHandVertexIndices.Add(VertexIndex);
			if (RightWeight >= MinimumWeight) RightHandVertexIndices.Add(VertexIndex);
		}
	}
	return !LeftHandVertexIndices.IsEmpty() && !RightHandVertexIndices.IsEmpty();
}

bool UHumanoidInteractionComponent::BuildHandReferenceFrame(
	const FName Wrist, const bool bLeftHand, FVector& OutFingerAxisInWrist,
	FVector& OutPalmAxisInWrist, const UAnimSequence* Sequence) const
{
	const USkeletalMeshComponent* Mesh = GetMesh();
	if (!Mesh || Mesh->GetBoneIndex(Wrist) == INDEX_NONE) return false;
	const TArray<FName> Knuckles = ResolveKnuckles(*Mesh, bLeftHand);
	if (Knuckles.Num() < 2)
	{
		const USkeletalMesh* Asset = Mesh->GetSkeletalMeshAsset();
		return Asset && HumanoidRig::ResolveRigidHandAxes(
			*Asset, Wrist, bLeftHand, OutFingerAxisInWrist, OutPalmAxisInWrist);
	}
	FTransform WristTransform;
	if (Sequence)
	{
		if (!GetSequenceComponentTransformAtTime(
			Sequence, Wrist, 0.0, WristTransform)) return false;
	}
	else
	{
		WristTransform = Mesh->GetBoneTransform(
			Wrist, ERelativeTransformSpace::RTS_World);
	}
	const FVector WristLocation = WristTransform.GetLocation();
	auto BoneLocation = [Mesh, Sequence](const FName Bone, FVector& OutLocation)
	{
		if (Sequence)
		{
			FTransform Transform;
			if (!GetSequenceComponentTransformAtTime(
				Sequence, Bone, 0.0, Transform)) return false;
			OutLocation = Transform.GetLocation();
			return true;
		}
		OutLocation = Mesh->GetBoneLocation(Bone, EBoneSpaces::WorldSpace);
		return true;
	};
	FVector KnuckleCenter = FVector::ZeroVector;
	for (const FName Bone : Knuckles)
	{
		FVector Location;
		if (!BoneLocation(Bone, Location)) return false;
		KnuckleCenter += Location;
	}
	KnuckleCenter /= static_cast<float>(Knuckles.Num());
	const FVector FingerWorld = (KnuckleCenter - WristLocation).GetSafeNormal();
	FVector IndexLocation;
	FVector PinkyLocation;
	if (!BoneLocation(Knuckles[0], IndexLocation)
		|| !BoneLocation(Knuckles.Last(), PinkyLocation)) return false;
	FVector AcrossWorld = IndexLocation - PinkyLocation;
	AcrossWorld = (AcrossWorld - FingerWorld
		* FVector::DotProduct(AcrossWorld, FingerWorld)).GetSafeNormal();
	FVector PalmWorld = FVector::CrossProduct(AcrossWorld, FingerWorld).GetSafeNormal();
	if (!bLeftHand) PalmWorld *= -1.0f;
	if (FingerWorld.IsNearlyZero() || PalmWorld.IsNearlyZero()) return false;
	const FQuat InverseWristRotation = WristTransform.GetRotation().Inverse();
	OutFingerAxisInWrist = InverseWristRotation.RotateVector(FingerWorld).GetSafeNormal();
	OutPalmAxisInWrist = InverseWristRotation.RotateVector(PalmWorld).GetSafeNormal();
	return !OutFingerAxisInWrist.IsNearlyZero() && !OutPalmAxisInWrist.IsNearlyZero();
}

void UHumanoidInteractionComponent::RefreshSkinnedVertexPositions()
{
	SkinnedVertexPositions.Reset();
	USkeletalMeshComponent* Mesh = GetMesh();
	const FSkeletalMeshRenderData* RenderData = Mesh ? Mesh->GetSkeletalMeshRenderData() : nullptr;
	FSkinWeightVertexBuffer* SkinWeights = Mesh ? Mesh->GetSkinWeightBuffer(0) : nullptr;
	if (!Mesh || !RenderData || RenderData->LODRenderData.IsEmpty() || !SkinWeights
		|| LeftHandVertexIndices.IsEmpty() || RightHandVertexIndices.IsEmpty())
	{
		return;
	}
	TArray<FMatrix44f> RefToLocals;
	Mesh->CacheRefToLocalMatrices(RefToLocals);
	USkeletalMeshComponent::ComputeSkinnedPositions(
		Mesh, SkinnedVertexPositions, RefToLocals,
		RenderData->LODRenderData[0], *SkinWeights);
}

float UHumanoidInteractionComponent::MeasureHandForwardExtent(
	const FName Wrist, const FVector& SurfaceNormal, FVector& OutLeadingWorld) const
{
	const USkeletalMeshComponent* Mesh = GetMesh();
	if (!Mesh) return PushSpec.HandSurfacePaddingCm;
	const FVector WristWorld = Mesh->GetBoneLocation(Wrist, EBoneSpaces::WorldSpace);
	OutLeadingWorld = WristWorld;
	const FVector IntoObject = -SurfaceNormal.GetSafeNormal();
	const TArray<int32>& HandVertices = Wrist == LeftWrist
		? LeftHandVertexIndices : RightHandVertexIndices;
	if (!HandVertices.IsEmpty() && !SkinnedVertexPositions.IsEmpty())
	{
		float MeshExtent = 0.0f;
		const FTransform ComponentTransform = Mesh->GetComponentTransform();
		for (const int32 VertexIndex : HandVertices)
		{
			if (!SkinnedVertexPositions.IsValidIndex(VertexIndex)) continue;
			const FVector VertexWorld = ComponentTransform.TransformPosition(
				FVector(SkinnedVertexPositions[VertexIndex]));
			const float Extent = FVector::DotProduct(VertexWorld - WristWorld, IntoObject);
			if (Extent > MeshExtent) { MeshExtent = Extent; OutLeadingWorld = VertexWorld; }
		}
		return MeshExtent;
	}
	const TArray<FName>& ContactBones = Wrist == LeftWrist
		? LeftHandContactBones : RightHandContactBones;
	float BoneExtent = 0.0f;
	for (const FName Bone : ContactBones)
	{
		if (Mesh->GetBoneIndex(Bone) == INDEX_NONE) continue;
		const FVector BoneWorld = Mesh->GetBoneLocation(Bone, EBoneSpaces::WorldSpace);
		const float Extent = FVector::DotProduct(BoneWorld - WristWorld, IntoObject);
		if (Extent > BoneExtent) { BoneExtent = Extent; OutLeadingWorld = BoneWorld; }
	}
	OutLeadingWorld += IntoObject * PushSpec.HandSurfacePaddingCm;
	return BoneExtent + PushSpec.HandSurfacePaddingCm;
}

bool UHumanoidInteractionComponent::MeasureHandOrientation(
	const FName Wrist, const bool bLeftHand, const FVector& DesiredPalmWorld,
	float& OutPalmAngleDegrees, float& OutFingerUpAngleDegrees) const
{
	const USkeletalMeshComponent* Mesh = GetMesh();
	if (!Mesh) return false;
	const TArray<FName> Knuckles = ResolveKnuckles(*Mesh, bLeftHand);
	FVector Finger;
	FVector Palm;
	if (Knuckles.Num() < 2)
	{
		const FQuat WristRotation = Mesh->GetBoneTransform(Wrist, RTS_World).GetRotation();
		Finger = WristRotation.RotateVector(bLeftHand ? LeftFingerAxisInWrist : RightFingerAxisInWrist);
		Palm = WristRotation.RotateVector(bLeftHand ? LeftPalmAxisInWrist : RightPalmAxisInWrist);
	}
	else
	{
		const FVector WristWorld = Mesh->GetBoneLocation(Wrist, EBoneSpaces::WorldSpace);
		const FVector IndexWorld = Mesh->GetBoneLocation(Knuckles[0], EBoneSpaces::WorldSpace);
		const FVector PinkyWorld = Mesh->GetBoneLocation(Knuckles.Last(), EBoneSpaces::WorldSpace);
		FVector Center = FVector::ZeroVector;
		for (const FName Bone : Knuckles)
		{
			Center += Mesh->GetBoneLocation(Bone, EBoneSpaces::WorldSpace);
		}
		Center /= static_cast<float>(Knuckles.Num());
		Finger = (Center - WristWorld).GetSafeNormal();
		Palm = FVector::CrossProduct(IndexWorld - PinkyWorld, Finger).GetSafeNormal();
		if (!bLeftHand) Palm *= -1.0f;
	}
	if (Finger.IsNearlyZero() || Palm.IsNearlyZero() || DesiredPalmWorld.IsNearlyZero())
	{
		return false;
	}
	OutPalmAngleDegrees = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(
		FVector::DotProduct(Palm, DesiredPalmWorld.GetSafeNormal()), -1.0f, 1.0f)));
	OutFingerUpAngleDegrees = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(
		FVector::DotProduct(Finger, FVector::UpVector), -1.0f, 1.0f)));
	return true;
}

bool UHumanoidInteractionComponent::ComputeArmTarget(
	const FName Shoulder, const FName Elbow, const FName Wrist,
	FVector& OutTargetComponent, float& OutErrorCm,
	float& OutSurfaceClearanceCm, float& OutForwardExtentCm,
	FVector& OutPalmDirectionComponent, float& OutContactHeightCm,
	float& OutGripCurlAlpha, float& OutAcquisitionErrorCm)
{
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Mesh) return false;
	const FVector WristWorld = Mesh->GetBoneLocation(Wrist, EBoneSpaces::WorldSpace);
	const FVector ShoulderWorld = Mesh->GetBoneLocation(
		Shoulder, EBoneSpaces::WorldSpace);
	FVector SurfacePoint;
	FVector SurfaceNormal;
	const bool bLeftHand = Wrist == LeftWrist;
	const bool bAnchored = bLeftHand
		? bLeftPullGripAnchored : bRightPullGripAnchored;
	const FTransform TargetTransform = Target->GetActorTransform();
	if (bAnchored)
	{
		SurfacePoint = TargetTransform.TransformPosition(bLeftHand
			? LeftPullGripLocalPoint : RightPullGripLocalPoint);
		SurfaceNormal = TargetTransform.TransformVectorNoScale(bLeftHand
			? LeftPullGripLocalNormal : RightPullGripLocalNormal).GetSafeNormal();
		OutGripCurlAlpha = bLeftHand ? LeftPullGripCurl : RightPullGripCurl;
	}
	else
	{
		if (!FindSurfaceContact(WristWorld, SurfacePoint, SurfaceNormal,
			&OutGripCurlAlpha, &ShoulderWorld, bLeftHand)) return false;
		if (bPullInteraction && OutGripCurlAlpha > KINDA_SMALL_NUMBER
			&& ElapsedSeconds >= PushSpec.BlendInSeconds)
		{
			// Once contact has blended in, keep the same local point on the
			// moving object instead of chasing the gait-varying shoulder ray.
			if (bLeftHand)
			{
				LeftPullGripLocalPoint = TargetTransform.InverseTransformPosition(SurfacePoint);
				LeftPullGripLocalNormal = TargetTransform.InverseTransformVectorNoScale(SurfaceNormal);
				LeftPullGripCurl = OutGripCurlAlpha;
				bLeftPullGripAnchored = true;
			}
			else
			{
				RightPullGripLocalPoint = TargetTransform.InverseTransformPosition(SurfacePoint);
				RightPullGripLocalNormal = TargetTransform.InverseTransformVectorNoScale(SurfaceNormal);
				RightPullGripCurl = OutGripCurlAlpha;
				bRightPullGripAnchored = true;
			}
		}
	}
	const FBox TargetBounds = Target->GetComponentsBoundingBox(true);
	OutContactHeightCm = TargetBounds.IsValid
		? SurfacePoint.Z - TargetBounds.Min.Z : 0.0f;
	FVector LeadingWorld = WristWorld;
	OutForwardExtentCm = MeasureHandForwardExtent(Wrist, SurfaceNormal, LeadingWorld);
	const bool bRailGrip = bPullInteraction && OutGripCurlAlpha > KINDA_SMALL_NUMBER;
	if (bRailGrip)
	{
		// The open-hand extreme includes fingertips and changes through
		// the gait. Use a stable palm-thickness offset so the wrist does not
		// slide relative to the object-local grip anchor during pull.
		OutForwardExtentCm = 2.0f;
	}
	FVector DesiredWorld = SurfacePoint + SurfaceNormal
		* (PushSpec.SurfaceClearanceCm + OutForwardExtentCm);
	if (bRailGrip)
	{
		// The authored fingers extend through the bar when the wrist sits
		// at its centre height. Lift the wrist so the curled fingers pass over
		// the rail instead of intersecting its solid cross-section.
		DesiredWorld.Z += 9.0f;
	}

	const FVector ElbowWorld = Mesh->GetBoneLocation(Elbow, EBoneSpaces::WorldSpace);
	const float ArmLength = FVector::Distance(ShoulderWorld, ElbowWorld)
		+ FVector::Distance(ElbowWorld, WristWorld);
	const FTransform ComponentTransform = Mesh->GetComponentTransform();
	FVector SolvedWorld = DesiredWorld;
	const FVector ShoulderToTarget = DesiredWorld - ShoulderWorld;
	const float MaxReach = ArmLength * PushSpec.MaxReachScale;
	if (ShoulderToTarget.Size() > MaxReach)
	{
		// During the authored approach, a hand can start just outside its final
		// reach. Keep solving toward the surface without stretching past the
		// configured limit; the true contact error remains visible in Status.
		SolvedWorld = ShoulderWorld + ShoulderToTarget.GetSafeNormal() * MaxReach;
	}
	OutSurfaceClearanceCm = FVector::DotProduct(
		SolvedWorld - SurfacePoint, SurfaceNormal) - OutForwardExtentCm;
	OutTargetComponent = ComponentTransform.InverseTransformPosition(SolvedWorld);
	OutPalmDirectionComponent = ComponentTransform.InverseTransformVectorNoScale(
		bRailGrip ? -FVector::UpVector : -SurfaceNormal).GetSafeNormal();
	OutErrorCm = FVector::Distance(WristWorld, DesiredWorld);
	OutAcquisitionErrorCm = OutErrorCm;
	if (!bPullInteraction && PushSpec.Mode == EHumanoidInteractionMode::Physical)
	{
		OutSurfaceClearanceCm = FVector::DotProduct(WristWorld - SurfacePoint, SurfaceNormal)
			- OutForwardExtentCm;
		// A palm can touch anywhere on this collision face. Using distance
		// to the point directly in front of the wrist penalizes long fingers.
		if (const UPrimitiveComponent* Root = Cast<UPrimitiveComponent>(Target->GetRootComponent()))
		{
			FVector Closest;
			const float Distance = Root->GetClosestPointOnCollision(LeadingWorld, Closest);
			if (Distance >= 0.0f)
				OutAcquisitionErrorCm = FMath::Max(Distance, FMath::Abs(OutSurfaceClearanceCm));
		}
	}
	if (PushSpec.bDrawDebug && GetWorld())
	{
		DrawDebugSphere(GetWorld(), SurfacePoint, 3.0f, 8, FColor::Red, false, 0.0f);
		DrawDebugSphere(GetWorld(), DesiredWorld, 3.0f, 8, FColor::Green, false, 0.0f);
		DrawDebugLine(GetWorld(), SurfacePoint, DesiredWorld,
			FColor::Yellow, false, 0.0f, 0, 1.5f);
		DrawDebugLine(GetWorld(), ShoulderWorld,
			DesiredWorld, FColor::Cyan, false, 0.0f, 0, 1.0f);
	}
	return true;
}

void UHumanoidInteractionComponent::TickComponent(
	float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
	if (Status.State == EHumanoidInteractionState::Approaching)
	{
		if (!IsValid(Target))
		{
			Fail(TEXT("Push target was destroyed during approach"));
			return;
		}
		AActor* Owner = GetOwner();
		if (!Owner)
		{
			Fail(TEXT("Humanoid became unavailable during push approach"));
			return;
		}
		// A pull grip has a fixed reach. Starting ten centimetres before the
		// requested approach point silently defeats small stand-off adjustments.
		// A requested zero acceptance radius still needs a small numerical
		// tolerance: navigation can land at the float-represented goal without
		// producing bit-identical coordinates on the following component tick.
		const float StartRadius = (bPullInteraction || bCarryInteraction || bKickInteraction
			|| bBoxingInteraction || bPressButtonInteraction)
			? FMath::Max(ApproachAcceptanceRadiusCm, 0.1f)
			: ApproachAcceptanceRadiusCm + 10.0f;
		const float ApproachDistance = FVector::Dist2D(
			Owner->GetActorLocation(), ApproachLocation);
		// Handoff depends on the path follower, not an arbitrary 30 cm cutoff.
		const ACharacter* CarryCharacter = Cast<ACharacter>(Owner);
		const AAIController* CarryController = CarryCharacter
			? Cast<AAIController>(CarryCharacter->GetController()) : nullptr;
		const bool bCarryPathIdle = CarryController && CarryController->GetPathFollowingComponent()
			&& CarryController->GetPathFollowingComponent()->GetStatus() == EPathFollowingStatus::Idle;
        // A projected navigation endpoint may differ slightly from the exact
        // grip stance. Pull owns only the final short, collision-swept alignment.
        if(bPullInteraction && (bCarryPathIdle || Status.Phase==TEXT("precise_approach")))
        {
            if(ApproachDistance>25.f)
            {
                Fail(FString::Printf(TEXT("Pull navigation stopped too far from grip stance (%.2f cm)"),ApproachDistance));
                return;
            }
            if(Status.Phase!=TEXT("precise_approach"))
            {
                Status.Phase=TEXT("precise_approach");
                if(APawn* Pawn=Cast<APawn>(Owner))
                    if(AController* Controller=Pawn->GetController())Controller->StopMovement();
                PullApproachProgressLocation=Owner->GetActorLocation();
                PullApproachNoProgressSeconds=0.f;
            }
            if(ApproachDistance>StartRadius)
            {
                if(FVector::Dist2D(Owner->GetActorLocation(),PullApproachProgressLocation)>.25f)
                {
                    PullApproachProgressLocation=Owner->GetActorLocation();
                    PullApproachNoProgressSeconds=0.f;
                }
                else PullApproachNoProgressSeconds+=DeltaTime;
                if(PullApproachNoProgressSeconds>2.f)
                {
                    Fail(FString::Printf(TEXT("Pull final stance blocked by collision (%.2f cm remaining)"),ApproachDistance));
                    return;
                }
                FVector Correction=ApproachLocation-Owner->GetActorLocation();Correction.Z=0;
                Owner->SetActorLocation(Owner->GetActorLocation()+Correction.GetClampedToMaxSize(60.f*DeltaTime),true);
                return;
            }
            if(PushSpec.bFaceTarget)
            {
                FRotator Rotation=Owner->GetActorRotation();
                const float Yaw=(-PushSpec.PushDirection).Rotation().Yaw;
                Rotation.Yaw=FMath::FixedTurn(Rotation.Yaw,Yaw,180.f*DeltaTime);
                Owner->SetActorRotation(Rotation);
                if(FMath::Abs(FMath::FindDeltaAngleDegrees(Rotation.Yaw,Yaw))>1.f)return;
            }
        }
		if (bCarryInteraction)
		{
			if (FVector::Dist2D(Owner->GetActorLocation(), CarryApproachProgressLocation) > 0.5f)
			{
				CarryApproachLastDistance = ApproachDistance;
				CarryApproachProgressLocation = Owner->GetActorLocation();
				CarryApproachNoProgressSeconds = 0.0f;
			}
			else CarryApproachNoProgressSeconds += DeltaTime;
			if (CarryApproachNoProgressSeconds > 2.0f)
			{
				Fail(FString::Printf(TEXT("Carry precise approach blocked (remaining %.1f cm)"), ApproachDistance));
				return;
			}
		}
		// Publish ownership before aborting the AI move. Clients must keep
		// polling this interaction while its collision-swept final approach and
		// facing adjustment run, rather than treating the old path as failed.
		const auto TakeCarryApproachControl = [this, Owner]()
		{
			if (Status.Phase != TEXT("precise_approach"))
			{
				Status.Phase = TEXT("precise_approach");
				if (APawn* Pawn = Cast<APawn>(Owner))
					if (AController* Controller = Pawn->GetController()) Controller->StopMovement();
			}
		};
		const float MaxManualCarryApproachCm = (bCarryPathIdle || CarryApproachNoProgressSeconds > 0.3f) ? 65.0f : 15.0f;
		const bool bManualCarryApproach = bCarryInteraction
			&& ApproachDistance > StartRadius
			&& ApproachDistance <= MaxManualCarryApproachCm;
		const bool bManualKickApproach = bKickInteraction
			&& ApproachDistance > StartRadius && ApproachDistance <= 15.0f;
		if (bManualCarryApproach || bManualKickApproach)
		{
			// Recast keeps the capsule one erosion margin away from a blocking
			// prop. Finish this short contact approach with a swept move so a zero
			// acceptance radius means the requested physical stance, rather than
			// the nearest NavMesh point. Collision still limits the move.
			if (bManualCarryApproach)
			{
				TakeCarryApproachControl();
			}
			else if (ACharacter* Character = Cast<ACharacter>(Owner))
			{
				if (AController* Controller = Character->GetController())
				{
					Controller->StopMovement();
				}
			}
			const FVector Current = Owner->GetActorLocation();
			FVector Correction = ApproachLocation - Current;
			Correction.Z = 0.0f;
			Correction = Correction.GetClampedToMaxSize(80.0f * DeltaTime);
			Owner->SetActorLocation(Current + Correction, true);
			FVector FaceDirection = Target->GetActorLocation() - Current;
			FaceDirection.Z = 0.0f;
			if (FaceDirection.Normalize())
			{
				FRotator Rotation = Owner->GetActorRotation();
				Rotation.Yaw = FMath::FixedTurn(Rotation.Yaw,
					FaceDirection.Rotation().Yaw, 180.0f * DeltaTime);
				Owner->SetActorRotation(Rotation);
			}
			return;
		}
		if (ApproachDistance <= StartRadius)
		{
			if (bPressButtonInteraction && PressButtonSpec.bFaceTarget)
			{
				AWalkAnywhereButton* Button = Cast<AWalkAnywhereButton>(Target);
				const FVector Direction = Button
					? Button->GetPressDirectionWorld().GetSafeNormal2D()
					: FVector::ZeroVector;
				if (Direction.IsNearlyZero())
				{
					Fail(TEXT("Button has no valid facing direction during approach alignment"));
					return;
				}
				if (!bPressButtonApproachAlignmentActive)
				{
					if (ACharacter* Character = Cast<ACharacter>(Owner))
					{
						if (AController* Controller = Character->GetController())
						{
							Controller->StopMovement();
						}
						if (UCharacterMovementComponent* Movement =
							Character->GetCharacterMovement())
						{
							Movement->StopMovementImmediately();
							Movement->bOrientRotationToMovement = false;
						}
					}
					bPressButtonApproachAlignmentActive = true;
					PressButtonApproachAlignmentElapsedSeconds = 0.0f;
					PressButtonApproachStartRotation = Owner->GetActorRotation();
					PressButtonApproachTargetRotation =
						PressButtonApproachStartRotation;
					PressButtonApproachTargetRotation.Yaw = Direction.Rotation().Yaw;
					PressButtonApproachAlignmentDurationSeconds = 0.5f;
					if (const UAnimActionComponent* AnimationComponent =
						Owner->FindComponentByClass<UAnimActionComponent>())
					{
						PressButtonApproachAlignmentDurationSeconds =
							AnimationComponent->GetTransitionDuration();
					}
					const float RequiredTurnSeconds = FMath::Abs(
						FMath::FindDeltaAngleDegrees(
							PressButtonApproachStartRotation.Yaw,
							PressButtonApproachTargetRotation.Yaw)) / 120.0f;
					PressButtonApproachAlignmentDurationSeconds = FMath::Max(
						PressButtonApproachAlignmentDurationSeconds,
						RequiredTurnSeconds);
				}
				PressButtonApproachAlignmentElapsedSeconds +=
					FMath::Max(DeltaTime, 0.0f);
				const float AlignmentDuration = FMath::Max(
					PressButtonApproachAlignmentDurationSeconds, KINDA_SMALL_NUMBER);
				const float LinearAlpha = FMath::Clamp(
					PressButtonApproachAlignmentElapsedSeconds / AlignmentDuration,
					0.0f, 1.0f);
				const float Alpha = FMath::InterpEaseInOut(
					0.0f, 1.0f, LinearAlpha, 2.0f);
				const float DeltaYaw = FMath::FindDeltaAngleDegrees(
					PressButtonApproachStartRotation.Yaw,
					PressButtonApproachTargetRotation.Yaw);
				FRotator Facing = PressButtonApproachStartRotation;
				Facing.Yaw = FMath::UnwindDegrees(
					PressButtonApproachStartRotation.Yaw + DeltaYaw * Alpha);
				Owner->SetActorRotation(Facing, ETeleportType::None);
				Status.Phase = TEXT("aligning");
				// Navigation can finish within its acceptance radius. Finish the stance
				// under sweep before treating it as the fixed base for pressing.
				const FVector Current = Owner->GetActorLocation();
				const FVector Delta(ApproachLocation.X - Current.X, ApproachLocation.Y - Current.Y, 0.0);
				FHitResult Hit;
				Owner->SetActorLocation(Current + Delta.GetClampedToMaxSize(80.0f * DeltaTime), true, &Hit);
				if (LinearAlpha < 1.0f) return;
				if (FVector::Dist2D(Owner->GetActorLocation(), ApproachLocation) > 0.25f)
				{
					if (Hit.bBlockingHit) Fail(TEXT("Button stance blocked by collision"));
					return;
				}
				bPressButtonApproachAlignmentActive = false;
			}
			if (bCarryInteraction) TakeCarryApproachControl();
			if (bPullInteraction
				|| PushSpec.Mode == EHumanoidInteractionMode::Physical)
			{
				// Navigation can report Reached while leaving a lateral
				// error inside its acceptance radius. Finish that small sideways
				// move before grasping so the two hands occupy symmetric lanes.
				const FVector Current = Owner->GetActorLocation();
				FVector Lateral = Current - ApproachLocation;
				Lateral.Z = 0.0f;
				const FVector Along = PushSpec.PushDirection.GetSafeNormal2D();
				Lateral -= Along * FVector::DotProduct(Lateral, Along);
				if (Lateral.Size2D() > 1.5f)
				{
					const FVector Correction = -Lateral.GetClampedToMaxSize(
						80.0f * DeltaTime);
					Owner->SetActorLocation(Current + Correction, true);
					return;
				}
			}
			AActor* PendingTarget = Target;
			if (bPressButtonInteraction)
			{
				const FPressButtonInteractionSpec PendingButtonSpec = PressButtonSpec;
				StartPressButtonInternal(PendingTarget, PendingButtonSpec);
				return;
			}
			if (bBoxingInteraction)
			{
				const FBoxingInteractionSpec PendingBoxingSpec = BoxingSpec;
				StartBoxingInternal(PendingTarget, PendingBoxingSpec);
				return;
			}
			if (bKickInteraction)
			{
				const FKickInteractionSpec PendingKickSpec = KickSpec;
				StartKickInternal(PendingTarget, PendingKickSpec);
				return;
			}
			if (bCarryInteraction)
			{
				// Finish facing the selected box face before the pickup clip starts.
				if (CarrySpec.bFaceTarget)
				{
					const FVector Facing = (Target->GetActorLocation() - Owner->GetActorLocation()).GetSafeNormal2D();
					const float TargetYaw = Facing.Rotation().Yaw;
					FRotator Rotation = Owner->GetActorRotation();
					const float PreviousYaw = Rotation.Yaw;
					const float TurnRate = FMath::IsFinite(CarrySpec.TurnRateDegreesPerSecond)
						&& CarrySpec.TurnRateDegreesPerSecond > 0.0f ? CarrySpec.TurnRateDegreesPerSecond : 180.0f;
					Rotation.Yaw = FMath::FixedTurn(Rotation.Yaw, TargetYaw, TurnRate * DeltaTime);
					Owner->SetActorRotation(Rotation);
					if (FMath::Abs(FMath::FindDeltaAngleDegrees(PreviousYaw, Rotation.Yaw)) > KINDA_SMALL_NUMBER)
						CarryApproachNoProgressSeconds = 0.0f;
					if (FMath::Abs(FMath::FindDeltaAngleDegrees(Rotation.Yaw, TargetYaw)) > 1.0f) return;
				}
				const FCarryInteractionSpec PendingCarrySpec = CarrySpec;
				StartCarryInternal(PendingTarget, PendingCarrySpec);
				return;
			}
			const FPushInteractionSpec PendingSpec = PushSpec;
			StartLinearInteraction(PendingTarget, PendingSpec, bPullInteraction);
		}
		return;
	}
	if (Status.State == EHumanoidInteractionState::Stopping)
	{
		if (!InteractionAnimInstance || StopAnimationDurationSeconds <= KINDA_SMALL_NUMBER)
		{
			Fail(TEXT("Interaction stop animation became unavailable"));
			return;
		}
		Status.AnimationTimeSeconds = FMath::Clamp(
			InteractionAnimInstance->GetCurrentTime(), 0.0f, StopAnimationDurationSeconds);
		Status.AnimationPhase = Status.AnimationTimeSeconds
			/ StopAnimationDurationSeconds;
		if (Status.AnimationTimeSeconds
			>= StopAnimationDurationSeconds - (1.0f / 120.0f))
		{
			FinalizeStopAnimation();
		}
		return;
	}
	if (Status.State == EHumanoidInteractionState::Settling)
	{
		if (!IsValid(Target))
		{
			RestoreInteractionMode();
			bPhysicalSettling = false;
			Fail(TEXT("Push target was destroyed while settling"));
			return;
		}
		SettlingElapsedSeconds += DeltaTime;
		UpdateTargetRuntimeStatus();
		float MaxAngularSpeedDegrees = 0.0f;
		for (const FPrimitivePhysicsState& Saved : SavedTargetPhysics)
		{
			if (const UPrimitiveComponent* Primitive = Saved.Primitive.Get())
			{
				MaxAngularSpeedDegrees = FMath::Max(
					MaxAngularSpeedDegrees,
					Primitive->GetPhysicsAngularVelocityInDegrees().Size());
			}
		}
		const bool bSettled = SettlingElapsedSeconds >= 0.25f
			&& Status.TargetSpeedCmPerSecond <= 1.0f
			&& MaxAngularSpeedDegrees <= 2.0f;
		if (bSettled || SettlingElapsedSeconds >= 5.0f)
		{
			RestoreInteractionMode();
			if (bForcedPoseTick)
			{
				if (USkeletalMeshComponent* Mesh = GetMesh())
				{
					Mesh->VisibilityBasedAnimTickOption =
						static_cast<EVisibilityBasedAnimTickOption>(SavedVisibilityBasedAnimTickOption);
				}
				bForcedPoseTick = false;
			}
			bPhysicalSettling = false;
			Status.State = EHumanoidInteractionState::Stopped;
			Target = nullptr;
			SetComponentTickEnabled(false);
		}
		return;
	}
	if (Status.State != EHumanoidInteractionState::Active || !IsValid(Target))
	{
		if (!IsValid(Target)) Fail(TEXT("Push target was destroyed during interaction"));
		return;
	}
	if (bDoorHandleReach)
	{
		TickDoorHandleReach(DeltaTime);
		return;
	}
	if (bKickInteraction)
	{
		TickKick(DeltaTime);
		return;
	}
	if (bBoxingInteraction)
	{
		TickBoxing(DeltaTime);
		return;
	}
	if (bPressButtonInteraction)
	{
		TickPressButton(DeltaTime);
		return;
	}
	if (bCarryInteraction)
	{
		TickCarry(DeltaTime);
		return;
	}
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Owner || !Mesh)
	{
		Fail(TEXT("Humanoid skeletal mesh became unavailable during push"));
		return;
	}
	ElapsedSeconds += DeltaTime;
	const FVector PushDirection = PushSpec.PushDirection.GetSafeNormal2D();
	const FVector BeforeMove = Owner->GetActorLocation();
	if (!bAuthoredPushFinished && PushMotionProfile.IsValid())
	{
		const float AnimationTime = GetPushAnimationTimeSeconds();
		const float ProfileDistance = PushMotionProfile.DistanceAtTime(AnimationTime);
		const bool bWrapped = PushSpec.bUseDestination
			&& AnimationTime + KINDA_SMALL_NUMBER < PreviousAnimationTimeSeconds;
		if (bWrapped && PushSpec.Mode == EHumanoidInteractionMode::Physical
			&& !bPullInteraction)
		{
			const float Remaining = FVector::Dist2D(Target->GetActorLocation(), PushSpec.Destination);
			// Hands can acquire during the stationary tail of the first clip.
			// Only a complete cycle after acquisition can demonstrate a stall.
			if (!bInteractionContactReady || (PushCycleStartDistanceCm.IsSet()
				&& PushCycleStartDistanceCm.GetValue() - Remaining < 1.0f))
			{
				Fail(bInteractionContactReady ? TEXT("Physical push made no progress toward its destination over an animation cycle")
					: TEXT("Physical push could not acquire both hand contacts during the clip"));
				return;
			}
			PushCycleStartDistanceCm = Remaining;
		}
		const float AuthoredDelta = bWrapped
			? PushMotionProfile.TotalTravelCm - PreviousProfileDistanceCm + ProfileDistance
			: ProfileDistance - PreviousProfileDistanceCm;
		// Pull starts on the travel side of the target. If the actor retreats
		// before both hands converge, the contact plane recedes every frame and
		// neither attachment nor physical contact can ever begin. Keep phase
		// sampling current while waiting, then translate from the next delta.
		const bool bCanTranslate = bInteractionContactReady
			|| (!bPullInteraction && PushSpec.Mode != EHumanoidInteractionMode::Physical);
		const float RequestedDelta = bCanTranslate
			? AuthoredDelta * Status.RootMotionScale : 0.0f;
		PreviousProfileDistanceCm = ProfileDistance;
		PreviousAnimationTimeSeconds = AnimationTime;
		Status.AnimationTimeSeconds = AnimationTime;
		Status.AnimationPhase = PushMotionProfile.DurationSeconds > KINDA_SMALL_NUMBER
			? AnimationTime / PushMotionProfile.DurationSeconds : 1.0f;
		Status.AuthoredPhaseSpeedCmPerSecond =
			PushMotionProfile.VelocityAtTime(AnimationTime);
		Status.RequestedProfileSpeedCmPerSecond = bCanTranslate
			? Status.AuthoredPhaseSpeedCmPerSecond * Status.RootMotionScale : 0.0f;
		Status.RequestedTravelCm += RequestedDelta;
		if (!FMath::IsNearlyZero(RequestedDelta))
		{
			Owner->AddActorWorldOffset(
				PushDirection * RequestedDelta, true, nullptr, ETeleportType::None);
		}
		const float AcceptedDelta = FVector::DotProduct(
			Owner->GetActorLocation() - BeforeMove, PushDirection);
		Status.ActualTravelCm += AcceptedDelta;
		Status.bMovementBlocked = FMath::Abs(AcceptedDelta - RequestedDelta) > 0.05f;
		if (!PushSpec.bUseDestination
			&& AnimationTime >= PushMotionProfile.DurationSeconds - KINDA_SMALL_NUMBER)
		{
			FinishAuthoredPush();
			if (Status.State != EHumanoidInteractionState::Active) return;
		}
	}
	const float ActualHumanoidSpeed = DeltaTime > KINDA_SMALL_NUMBER
		? FMath::Max(0.0f, FVector::DotProduct(
			Owner->GetActorLocation() - BeforeMove, PushDirection) / DeltaTime)
		: 0.0f;
	Status.HumanoidSpeedCmPerSecond = ActualHumanoidSpeed;
	const float Alpha = PushSpec.BlendInSeconds <= KINDA_SMALL_NUMBER
		? 1.0f : FMath::Clamp(ElapsedSeconds / PushSpec.BlendInSeconds, 0.0f, 1.0f);
	const float PoseAlpha = FMath::InterpEaseInOut(0.0f, 1.0f, Alpha, 2.0f);
	Owner->SetActorRotation(FMath::Lerp(
		InitialActorRotation.Quaternion(),
		TargetActorRotation.Quaternion(), PoseAlpha));
	Mesh->SetRelativeLocation(InitialMeshRelativeLocation
		+ PoseOriginCompensation * PoseAlpha);
	FRotator CompensatedRotation = InitialMeshRelativeRotation;
	CompensatedRotation.Yaw = FRotator::NormalizeAxis(
		CompensatedRotation.Yaw + PoseYawCompensation * PoseAlpha);
	Mesh->SetRelativeRotation(CompensatedRotation);
	FVector LeftTarget;
	FVector RightTarget;
	FVector LeftPalmDirection;
	FVector RightPalmDirection;
	float LeftAcquisitionError, RightAcquisitionError;
	RefreshSkinnedVertexPositions();
	const bool bLeft = ComputeArmTarget(LeftShoulder, LeftElbow, LeftWrist,
		LeftTarget, Status.LeftHandErrorCm, Status.LeftHandSurfaceClearanceCm,
		Status.LeftHandForwardExtentCm, LeftPalmDirection,
		Status.LeftContactHeightCm, Status.LeftGripCurlAlpha, LeftAcquisitionError);
	const bool bRight = ComputeArmTarget(RightShoulder, RightElbow, RightWrist,
		RightTarget, Status.RightHandErrorCm, Status.RightHandSurfaceClearanceCm,
		Status.RightHandForwardExtentCm, RightPalmDirection,
		Status.RightContactHeightCm, Status.RightGripCurlAlpha, RightAcquisitionError);
	if (!bLeft || !bRight)
	{
		Fail(TEXT("Push target is outside one or both arms' reachable surface"));
		return;
	}
	if (!bPullInteraction && PushSpec.Mode == EHumanoidInteractionMode::Physical
		&& !bInteractionContactReady && Alpha >= 1.0f)
	{
		const float Gap = FMath::Min(Status.LeftHandSurfaceClearanceCm, Status.RightHandSurfaceClearanceCm)
			- PushSpec.SurfaceClearanceCm;
		const float Limit = PushSpec.InteractionSpeedCmPerSecond * DeltaTime;
		const FVector BeforeCorrection = Owner->GetActorLocation();
		Owner->AddActorWorldOffset(PushDirection * FMath::Clamp(Gap, -Limit, Limit), true);
		const float Accepted = FVector::DotProduct(Owner->GetActorLocation() - BeforeCorrection, PushDirection);
		Status.ActualTravelCm += Accepted;
		if (DeltaTime > KINDA_SMALL_NUMBER) Status.HumanoidSpeedCmPerSecond = FMath::Abs(Accepted) / DeltaTime;
	}
	if (PushSpec.Mode == EHumanoidInteractionMode::Physical
		&& bInteractionContactReady)
	{
		// Keep the acquired contact pose fixed in character local space.
		// Chasing the simulated object every frame retracts a push or creates
		// feedback between pull IK and the hand-to-object physics constraints.
		LeftTarget = PhysicalLeftHandTarget;
		RightTarget = PhysicalRightHandTarget;
	}
	if (InteractionAnimInstance)
	{
		const FTransform ComponentTransform = Mesh->GetComponentTransform();
        if(!bPullInteraction)
        {
            const FBox Bounds=Target->GetComponentsBoundingBox(true);
            if(Bounds.IsValid)
                InteractionAnimInstance->SetPushObstacle(
                    FTransform(FQuat::Identity,Bounds.GetCenter()).GetRelativeTransform(ComponentTransform),Bounds.GetExtent());
        }
        if(bPullInteraction)
        {
            const FBox Bounds=Target->GetComponentsBoundingBox(true);
            if(Bounds.IsValid)
                InteractionAnimInstance->SetPullObstacle(
                    FTransform(FQuat::Identity,Bounds.GetCenter()).GetRelativeTransform(ComponentTransform),Bounds.GetExtent());
        }
		const bool bRailGrip = bPullInteraction
			&& (Status.LeftGripCurlAlpha > KINDA_SMALL_NUMBER
				|| Status.RightGripCurlAlpha > KINDA_SMALL_NUMBER);
		const FVector FingerUpComponent = ComponentTransform
			.InverseTransformVectorNoScale(
				bRailGrip ? -PushDirection : FVector::UpVector).GetSafeNormal();
		InteractionAnimInstance->SetInteractionTargets(
			LeftTarget, RightTarget, LeftPalmDirection, RightPalmDirection,
			FingerUpComponent, LeftFingerAxisInWrist, RightFingerAxisInWrist,
			LeftPalmAxisInWrist, RightPalmAxisInWrist,
			Alpha, PushSpec.PalmAlignmentAlpha, PushSpec.MaxReachScale, true,
			Status.LeftGripCurlAlpha, Status.RightGripCurlAlpha);
	}
	if (PushSpec.Mode == EHumanoidInteractionMode::Physical
		&& !bInteractionContactReady)
	{
		const float ContactToleranceCm = bPullInteraction ? 10.0f : 5.0f;
		PhysicalContactStableFrames = Alpha >= 1.0f
			&& LeftAcquisitionError <= ContactToleranceCm
			&& RightAcquisitionError <= ContactToleranceCm
			? PhysicalContactStableFrames + 1 : 0;
		if (PhysicalContactStableFrames >= 3)
		{
			PhysicalLeftHandTarget = LeftTarget;
			PhysicalRightHandTarget = RightTarget;
			bInteractionContactReady = true;
			const FReferenceSkeleton& RefBones = Mesh->GetSkeletalMeshAsset()->GetRefSkeleton();
			const int32 LeftIndex = RefBones.FindBoneIndex(LeftWrist);
			const int32 RightIndex = RefBones.FindBoneIndex(RightWrist);
			if (UPhysicsAsset* FineAsset = Mesh->GetPhysicsAsset())
			{
				for (const TObjectPtr<USkeletalBodySetup>& Setup : FineAsset->SkeletalBodySetups)
				{
					if (!Setup) continue;
					const int32 Index = RefBones.FindBoneIndex(Setup->BoneName);
					if (Index == INDEX_NONE) continue;
					if (Index == LeftIndex || Index == RightIndex
						|| RefBones.BoneIsChildOf(Index, LeftIndex)
						|| RefBones.BoneIsChildOf(Index, RightIndex))
					{
						if (FBodyInstance* Body = Mesh->GetBodyInstance(Setup->BoneName))
						{
							for (int32 ShapeIndex = 0;
								ShapeIndex < Setup->AggGeom.GetElementCount(); ++ShapeIndex)
							{
								Body->SetShapeCollisionEnabled(ShapeIndex,
									ECollisionEnabled::QueryAndPhysics);
							}
						}
					}
				}
			}
			UE_LOG(LogTemp, Display, TEXT("MeshPhysical hand contact enabled at t=%.2f"),
				ElapsedSeconds);
		}
	}
	if (bPullInteraction && PushSpec.Mode != EHumanoidInteractionMode::Physical
		&& Alpha >= 1.0f && Status.LeftHandErrorCm <= 10.0f
		&& Status.RightHandErrorCm <= 10.0f)
	{
		bInteractionContactReady = true;
	}
    if(bPullInteraction && !bInteractionContactReady
        && ElapsedSeconds > FMath::Max(4.0f, PushSpec.BlendInSeconds + 3.0f))
    {
        Fail(FString::Printf(TEXT("Pull contact unreachable with fixed bone lengths (left %.2f cm, right %.2f cm)"),
            Status.LeftHandErrorCm, Status.RightHandErrorCm));
        return;
    }
	const FVector DesiredPalmWorld = bPullInteraction ? -PushDirection : PushDirection;
	MeasureHandOrientation(LeftWrist, true, DesiredPalmWorld,
		Status.LeftPalmAngleErrorDegrees, Status.LeftFingerUpAngleErrorDegrees);
	MeasureHandOrientation(RightWrist, false, DesiredPalmWorld,
		Status.RightPalmAngleErrorDegrees, Status.RightFingerUpAngleErrorDegrees);
	if (PushSpec.Mode == EHumanoidInteractionMode::Physical
		&& DeltaTime > 0.0f && FMath::Fmod(ElapsedSeconds, 2.0f) < DeltaTime)
	{
		const FBodyInstance* WristBody = Mesh->GetBodyInstance(LeftWrist);
		UE_LOG(LogTemp, Display,
			TEXT("MeshPhysical tick: t=%.2f wrist=%s wrist_sim=%d wrist_collision=%d target=%s velocity=%s hand_error=%.2f acquisition_error=(%.2f,%.2f)"),
			ElapsedSeconds, *Mesh->GetBoneLocation(LeftWrist).ToString(),
			WristBody && WristBody->IsInstanceSimulatingPhysics(),
			WristBody ? static_cast<int32>(WristBody->GetShapeCollisionEnabled(0)) : -1,
			*Target->GetActorLocation().ToString(),
			*CastChecked<UPrimitiveComponent>(Target->GetRootComponent())
				->GetPhysicsLinearVelocity().ToString(), Status.LeftHandErrorCm,
				LeftAcquisitionError, RightAcquisitionError);
	}
	if (bPullInteraction && PushSpec.Mode == EHumanoidInteractionMode::Physical
		&& bInteractionContactReady && !LeftGripConstraint
		&& ElapsedSeconds >= PushSpec.BlendInSeconds)
	{
		const FVector LeftWristWorld = Mesh->GetBoneLocation(
			LeftWrist, EBoneSpaces::WorldSpace);
		const FVector RightWristWorld = Mesh->GetBoneLocation(
			RightWrist, EBoneSpaces::WorldSpace);
		FVector LeftContact = LeftWristWorld;
		FVector RightContact = RightWristWorld;
		FVector IgnoredNormal;
		// Reuse the exact object-local points selected for hand IK. A second
		// surface query after the rail has been welded to the cabinet can hit
		// the broad cabinet face, placing the physical joint behind the rail.
		const FTransform GripTargetTransform = Target->GetActorTransform();
		bool bLeftContact = bLeftPullGripAnchored;
		if (bLeftContact)
		{
			LeftContact = GripTargetTransform.TransformPosition(LeftPullGripLocalPoint);
		}
		else
		{
			bLeftContact = FindSurfaceContact(
				LeftWristWorld, LeftContact, IgnoredNormal);
		}
		bool bRightContact = bRightPullGripAnchored;
		if (bRightContact)
		{
			RightContact = GripTargetTransform.TransformPosition(RightPullGripLocalPoint);
		}
		else
		{
			bRightContact = FindSurfaceContact(
				RightWristWorld, RightContact, IgnoredNormal);
		}
		if (bLeftContact && bRightContact
			&& Status.LeftHandErrorCm <= 10.0f
			&& Status.RightHandErrorCm <= 10.0f
			&& !ConstrainPhysicalPullGrip(LeftContact, RightContact))
		{
			Fail(TEXT("Could not create physical pull grip constraints"));
			return;
		}
	}
	if (PushSpec.Mode == EHumanoidInteractionMode::Animation && !bModeActivated
		&& Alpha >= 1.0f && Status.LeftHandErrorCm <= 10.0f
		&& Status.RightHandErrorCm <= 10.0f && !AttachAnimationTarget())
	{
		Fail(FString::Printf(TEXT("Could not attach push target to bone '%s'"),
			*PushSpec.AttachmentBone.ToString()));
	}
	UpdateTargetRuntimeStatus();
	if (UpdateDestinationStatus())
	{
		// A completed animation push is a terminal demonstration state. Do not
		// enter the generic push_stop clip: that clip hands control back to the
		// locomotion AnimBP and can reapply a different pelvis/root origin on the
		// next frame, which appears as a vertical root teleport followed by walk.
		// Retain the evaluated terminal interaction pose and the actor's current
		// transform instead. Pull keeps its authored stop transition because its
		// release pose has separate semantics.
		if (!bPullInteraction && PushSpec.Mode == EHumanoidInteractionMode::Animation)
		{
			FinishAuthoredPush();
			StopInteraction(false);
		}
		else
		{
			StopInteraction();
		}
		return;
	}
	bCarryInteraction = false;
	CarryPhase = ECarryPhase::None;
	bCarryElevatedPlacement = false;
	CarryPickupSequence = nullptr;
	CarryIdleSequence = nullptr;
	CarryWalkSequence = nullptr;
	CarryPlaceSequence = nullptr;
}

FVector UHumanoidInteractionComponent::GetCarryHoldForward() const
{
	const AActor* Owner = GetOwner();
	if (Owner && (CarryPhase == ECarryPhase::Travel
		|| CarryPhase == ECarryPhase::SettleFeet))
	{
		const FVector TravelForward = Owner->GetActorForwardVector().GetSafeNormal2D();
		if (!TravelForward.IsNearlyZero()) return TravelForward;
	}
	return CarryTaskForward.GetSafeNormal2D();
}

FVector UHumanoidInteractionComponent::GetCarryAnchorLocation() const
{
	// The task specifies the load height relative to the humanoid actor origin.
	const AActor* Owner = GetOwner();
	return Owner
		? Owner->GetActorLocation()
			+ GetCarryHoldForward() * CarrySpec.CarryForwardCm
			+ FVector::UpVector * CarrySpec.CarryHeightCm
		: FVector::ZeroVector;
}

FVector UHumanoidInteractionComponent::GetCarryTravelAnchorLocation() const
{
	const USkeletalMeshComponent* Mesh = GetMesh();
	FVector Anchor = GetCarryAnchorLocation();
	// Follow the shoulder girdle. The wrists are the
	// output of this same object-contact constraint; feeding them back into the
	// next object target creates a one-frame delayed loop that jumps at the walk
	// transition and drifts at every gait seam. A shoulder-relative load still
	// inherits authored torso bob and capsule turns while remaining an independent
	// input to the arm IK.
	if (Mesh && bCarryObjectShoulderOffsetInitialized
		&& Mesh->GetBoneIndex(LeftShoulder) != INDEX_NONE
		&& Mesh->GetBoneIndex(RightShoulder) != INDEX_NONE)
	{
		const FVector ShoulderMidpoint = 0.5f * (
			Mesh->GetBoneLocation(LeftShoulder, EBoneSpaces::WorldSpace)
			+ Mesh->GetBoneLocation(RightShoulder, EBoneSpaces::WorldSpace));
		const AActor* Owner = GetOwner();
		const FVector RotatedOffset = Owner
			? Owner->GetActorTransform().TransformVectorNoScale(CarryObjectShoulderOffset)
			: CarryObjectShoulderOffset;
		Anchor = ShoulderMidpoint + RotatedOffset;
	}
	if (CarryTravelHeightOverrideZ > -100000.0f)
	{
		Anchor.Z = CarryTravelHeightOverrideZ;
	}
	return Anchor;
}

bool UHumanoidInteractionComponent::IsCarryObjectPathClear(
	const FVector& From, const FVector& To) const
{
	if (!GetWorld() || !IsValid(Target) || !GetOwner()) return false;
	if (CarryObjectLocalBoundsExtent.IsNearlyZero()) return false;
	const FTransform Guide = GetCarryGuideTransform();
	const FVector Extent = CarryObjectLocalBoundsExtent * Guide.GetScale3D().GetAbs();
	const FQuat SweepRotation = Guide.GetRotation();
	// Sweep the oriented object bounds, not its enlarged world AABB. This is
	// still conservative for curved meshes, while avoiding false corner hits
	// solely caused by rotating a rectangular load. Keep the existing inset.
	const FCollisionShape Shape = FCollisionShape::MakeBox(FVector(
		FMath::Max(Extent.X - 0.5f, 1.0f),
		FMath::Max(Extent.Y - 0.5f, 1.0f),
		FMath::Max(Extent.Z - 0.5f, 1.0f)));
	const FVector CenterOffset = Guide.TransformVector(CarryObjectLocalBoundsCenter);
	FCollisionQueryParams Params(SCENE_QUERY_STAT(SimCarryObjectClearance), false);
	Params.AddIgnoredActor(GetOwner());
	Params.AddIgnoredActor(Target);
	FCollisionObjectQueryParams Objects;
	Objects.AddObjectTypesToQuery(ECC_WorldStatic);
	Objects.AddObjectTypesToQuery(ECC_WorldDynamic);
	FHitResult Hit;
	const bool bBlocked = GetWorld()->SweepSingleByObjectType(Hit,
		From + CenterOffset, To + CenterOffset, SweepRotation,
		Objects, Shape, Params);
	// Chaos contact margins can report a shallow initial overlap with the
	// support directly underneath a resting box, especially after the dynamic
	// body has rotated a fraction of a degree and enlarged its world AABB. Let
	// the box move upward or laterally out of that support contact. Obstacles at
	// the side/top and every non-starting hit remain authoritative.
	const bool bLeavingSupportingContact = bBlocked && Hit.bStartPenetrating
		&& Hit.ImpactPoint.Z <= From.Z - 0.5f * Extent.Z
		&& To.Z >= From.Z - 0.1f;
	if (bLeavingSupportingContact)
	{
		return true;
	}
	if (bBlocked)
	{
		UE_LOG(LogTemp, Warning,
			TEXT("[SimInteraction] carry object sweep blocked: from=%s to=%s obstacle=%s impact=%s start_penetrating=%d"),
			*From.ToString(), *To.ToString(),
			*GetNameSafe(Hit.GetActor()), *Hit.ImpactPoint.ToString(),
			Hit.bStartPenetrating);
	}
	return !bBlocked;
}

bool UHumanoidInteractionComponent::IsCarryObjectTurnClear(
	const FTransform& From, const FTransform& To) const
{
	if (!GetWorld() || !IsValid(Target)) return false;
	const FVector Extent = CarryObjectLocalBoundsExtent * From.GetScale3D().GetAbs();
	const float Angle = From.GetRotation().AngularDistance(To.GetRotation());
	const int32 Steps = FMath::Max(1, FMath::CeilToInt(FMath::RadiansToDegrees(Angle) / 2.0f));
	// Bound the short rotational sweep around its midpoint orientation as well
	// as translating it. The regular path sweep alone cannot see rotating corners.
	const float RotationMargin = (Extent.Size()
		+ (CarryObjectLocalBoundsCenter * From.GetScale3D()).Size())
		* 2.0f * FMath::Sin(Angle / (4.0f * Steps));
	const FCollisionShape Shape = FCollisionShape::MakeBox(
		(Extent - FVector(0.5f)).ComponentMax(FVector(1.0f)) + FVector(RotationMargin));
	FCollisionQueryParams Params(SCENE_QUERY_STAT(SimCarryObjectTurn), false);
	Params.AddIgnoredActor(GetOwner());
	Params.AddIgnoredActor(Target);
	FCollisionObjectQueryParams Objects;
	Objects.AddObjectTypesToQuery(ECC_WorldStatic);
	Objects.AddObjectTypesToQuery(ECC_WorldDynamic);
	for (int32 Step = 0; Step < Steps; ++Step)
	{
		const float A = float(Step) / Steps, B = float(Step + 1) / Steps;
		const FQuat Q = FQuat::Slerp(From.GetRotation(), To.GetRotation(), (A + B) * 0.5f).GetNormalized();
		const FVector Offset = Q.RotateVector(CarryObjectLocalBoundsCenter * From.GetScale3D());
		FHitResult Hit;
		if (GetWorld()->SweepSingleByObjectType(Hit,
			FMath::Lerp(From.GetLocation(), To.GetLocation(), A) + Offset,
			FMath::Lerp(From.GetLocation(), To.GetLocation(), B) + Offset,
			Q, Objects, Shape, Params)) return false;
	}
	return true;
}

bool UHumanoidInteractionComponent::StartCarryGlobalMove()
{
	ACharacter* Character = Cast<ACharacter>(GetOwner());
	UWorld* World = GetWorld();
	UNavigationSystemV1* Nav = World
		? FNavigationSystem::GetCurrent<UNavigationSystemV1>(World) : nullptr;
	if (!Character || !Nav)
	{
		Status.Error = TEXT("carry requires a character and NavMesh");
		return false;
	}
	const UCapsuleComponent* Capsule = Character->GetCapsuleComponent();
	const float HalfHeight = Capsule ? Capsule->GetScaledCapsuleHalfHeight() : 90.0f;
	if (Capsule)
	{
		FCollisionQueryParams Params(SCENE_QUERY_STAT(SimCarryStartOverlap), false);
		Params.AddIgnoredActor(Character);
		if (IsValid(Target)) Params.AddIgnoredActor(Target);
		const FCollisionShape Shape = FCollisionShape::MakeCapsule(
			FMath::Max(1.0f, Capsule->GetScaledCapsuleRadius() - 2.0f),
			FMath::Max(1.0f, HalfHeight - 2.0f));
		if (World->OverlapBlockingTestByChannel(Character->GetActorLocation(),
			Character->GetActorQuat(), ECC_Pawn, Shape, Params))
		{
			Status.Error = TEXT("carry start capsule overlaps a blocking object");
			return false;
		}
	}
	const FVector Foot = Character->GetActorLocation() - FVector::UpVector * HalfHeight;
	const float CapsuleRadius = Capsule ? Capsule->GetScaledCapsuleRadius() : 34.0f;
	// CarryForwardCm describes the authored hand-to-prop layout. Requiring one
	// additional prop half-depth here double-counted the object and left the
	// character outside arm reach. The final swept approach below stops the
	// capsule at the real destination support when that support is closer.
	float MinimumStandForwardCm = CapsuleRadius + 3.0f;
	if (!CarrySpec.bPickupAnimationContainsLift && IsValid(Target))
	{
		// The traditional non-search clips were authored with the load clear of
		// the capsule. Preserve that clearance; searched clips derive their own
		// tighter hand layout and rely on the physical approach below.
		const FBox TargetBounds = Target->GetComponentsBoundingBox(true);
		if (TargetBounds.IsValid)
		{
			const FVector Extent = TargetBounds.GetExtent();
			const float HalfDepth = FMath::Abs(CarryTaskForward.X) * Extent.X
				+ FMath::Abs(CarryTaskForward.Y) * Extent.Y;
			MinimumStandForwardCm = CapsuleRadius + HalfDepth + 1.0f;
		}
	}
	const float StandForwardCm = FMath::Max(
		CarrySpec.CarryForwardCm, MinimumStandForwardCm);
	const FVector Stand = CarrySpec.Destination
		- CarryTaskForward * StandForwardCm;
	CarryPhysicalPlacementGoal = FVector(
		Stand.X, Stand.Y, Character->GetActorLocation().Z);
	// The source is the character's feet, not any navigable surface above the
	// character. A broad vertical query can snap to a walkable roof and make
	// the first path-following tick jump onto it.
	const FVector StartQueryExtent(60.0f, 60.0f, 45.0f);
	FNavLocation NavStart, NavGoal;
	if (!Nav->ProjectPointToNavigation(Foot, NavStart, StartQueryExtent))
	{
		Status.Error = TEXT("carry start is off NavMesh");
		return false;
	}
	// The destination support may occupy the nominal stand point. Select the
	// nearest capsule-clear NavMesh point behind it. Placement IK will bridge
	// the remaining distance between the carried box and its final position.
	bool bFoundStand = false;
	const float Radius = Capsule ? Capsule->GetScaledCapsuleRadius() : 34.0f;
	const FCollisionShape StandShape = FCollisionShape::MakeCapsule(
		FMath::Max(1.0f, Radius - 1.0f), FMath::Max(1.0f, HalfHeight - 1.0f));
	FCollisionQueryParams StandParams(SCENE_QUERY_STAT(SimCarryFinalStand), false);
	StandParams.AddIgnoredActor(Character);
	if (IsValid(Target)) StandParams.AddIgnoredActor(Target);
	for (float Extra = 0.0f; Extra <= 60.0f; Extra += 5.0f)
	{
		const FVector Candidate = Stand - CarryTaskForward * Extra;
		const FVector CandidateActor(Candidate.X, Candidate.Y,
			Character->GetActorLocation().Z);
		if (World->OverlapBlockingTestByChannel(CandidateActor,
			Character->GetActorQuat(), ECC_Pawn, StandShape, StandParams))
			continue;
		FNavLocation Projected;
		if (!Nav->ProjectPointToNavigation(
			FVector(Candidate.X, Candidate.Y, Foot.Z), Projected,
			FVector(12.0f, 12.0f, 45.0f)))
			continue;
		if (FVector::Dist2D(Projected.Location, Candidate) > 5.0f)
			continue;
		NavGoal = Projected;
		bFoundStand = true;
		break;
	}
	if (!bFoundStand)
	{
		Status.Error = TEXT("no capsule-clear NavMesh stand point near carry destination");
		return false;
	}
	if (FVector::Dist2D(NavStart.Location, Foot) > 15.0f
		|| FMath::Abs(NavStart.Location.Z - Foot.Z) > 15.0f)
	{
		Status.Error = FString::Printf(
			TEXT("carry NavMesh start projects away from feet: feet=%s nav=%s"),
			*Foot.ToString(), *NavStart.Location.ToString());
		return false;
	}
	UNavigationPath* Route = UNavigationSystemV1::FindPathToLocationSynchronously(
		World, NavStart.Location, NavGoal.Location, Character);
	if (!Route || !Route->IsValid() || Route->IsPartial()
		|| Route->PathPoints.Num() < 2)
	{
		Status.Error = TEXT("global carry NavMesh path is invalid or partial");
		return false;
	}
	CarryNavigationPathPoints = Route->PathPoints;
	FNavPathSharedPtr NativePath = Route->GetPath();
	if (!NativePath.IsValid())
	{
		Status.Error = TEXT("global carry NavMesh path has no native path");
		return false;
	}
	// Follow exactly the path we just validated. MoveToLocation would run a
	// second path query, possibly producing a different route.
	NativePath->EnableRecalculationOnInvalidation(false);
	AAIController* Controller = Cast<AAIController>(Character->GetController());
	if (!Controller)
	{
		Controller = World->SpawnActor<AAIController>();
		if (Controller) Controller->Possess(Character);
	}
	UCharacterMovementComponent* Movement = Character->GetCharacterMovement();
	if (!Controller || !Movement || !Controller->GetPathFollowingComponent())
	{
		Status.Error = TEXT("carry AI path following is unavailable");
		return false;
	}
	Controller->SetActorTickEnabled(true);
	Character->SetActorTickEnabled(true);
	Movement->Activate(true);
	HumanoidPathMovement::Configure(*Character,
		FMath::Max(CarrySpec.SpeedCmPerSecond, 20.0f));
	Movement->RotationRate.Yaw = CarrySpec.TurnRateDegreesPerSecond;
	Controller->StopMovement();
	FAIMoveRequest MoveRequest(NavGoal.Location);
	MoveRequest.SetAcceptanceRadius(
		FMath::Max(CarrySpec.DestinationToleranceCm, 3.0f));
	MoveRequest.SetReachTestIncludesAgentRadius(false);
	MoveRequest.SetReachTestIncludesGoalRadius(false);
	MoveRequest.SetProjectGoalLocation(false);
	MoveRequest.SetAllowPartialPath(false);
	const FAIRequestID Request = Controller->RequestMove(MoveRequest, NativePath);
	if (!Request.IsValid())
	{
		Status.Error = TEXT("global carry RequestMove failed");
		return false;
	}
	CarryNavigationGoal = NavGoal.Location;
	bCarryNavigationMoveRequested = true;
	CarryNavigationPreviousActorLocation = Character->GetActorLocation();
	CarryNavigationObjectOffset = Character->GetActorTransform()
		.InverseTransformVectorNoScale(GetCarryGuideLocation()
			- Character->GetActorLocation());
	bCarryNavigationLiftPending = GetCarryGuideLocation().Z
		< GetCarryAnchorLocation().Z - 0.5f;
	bCarryNavigationLiftActive = false;
	CarryNavigationLiftElapsedSeconds = 0.0f;
	UE_LOG(LogTemp, Display,
		TEXT("[SimInteraction] global carry path: points=%d start=%s nav_stand=%s physical_stand=%s low=%d"),
		CarryNavigationPathPoints.Num(), *Character->GetActorLocation().ToString(),
		*CarryNavigationGoal.ToString(), *CarryPhysicalPlacementGoal.ToString(),
		bCarryNavigationLiftPending);
	return true;
}

void UHumanoidInteractionComponent::StopCarryGlobalMove()
{
	if (ACharacter* Character = Cast<ACharacter>(GetOwner()))
	{
		if (AController* Controller = Character->GetController())
			Controller->StopMovement();
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			Movement->StopMovementImmediately();
			Movement->bOrientRotationToMovement = false;
		}
	}
	bCarryNavigationMoveRequested = false;
	bCarryPlacementStanceAdjusting = false;
}

void UHumanoidInteractionComponent::BeginCarryTravel()
{
	CarryPhaseElapsedSeconds = 0.0f;
	bCarryTravelAnimationSwitchPending = false;
	if (!InteractionAnimInstance) return;
	if (USkeletalMeshComponent* Mesh = GetMesh(); Mesh && CarrySpec.bUseDestination)
	{
		// Preserve the evaluated lift height on the phase-change frame. Snapping
		// directly to InitialMeshRelativeLocation moves both wrists by the full
		// pickup ground-alignment offset while the attached prop stays fixed.
		CarryTravelStartMeshRelativeLocation = Mesh->GetRelativeLocation();
		CarryGroundAlignmentOffsetCm = CarryTravelStartMeshRelativeLocation.Z
			- InitialMeshRelativeLocation.Z;
		if (AActor* Owner = GetOwner(); Owner && IsValid(Target)
			&& Mesh->GetBoneIndex(LeftShoulder) != INDEX_NONE
			&& Mesh->GetBoneIndex(RightShoulder) != INDEX_NONE)
		{
			const FVector ShoulderMidpoint = 0.5f * (
				Mesh->GetBoneLocation(LeftShoulder, EBoneSpaces::WorldSpace)
				+ Mesh->GetBoneLocation(RightShoulder, EBoneSpaces::WorldSpace));
			CarryObjectShoulderOffset = Owner->GetActorTransform()
				.InverseTransformVectorNoScale(
					Target->GetActorLocation() - ShoulderMidpoint);
			bCarryObjectShoulderOffsetInitialized = true;
		}
	}
	if (CarrySpec.bUseDestination)
	{
		if (!StartCarryGlobalMove())
		{
			Fail(FString::Printf(TEXT("Global carry route failed: %s"),
				*Status.Error));
			return;
		}
		CarryPhase = ECarryPhase::Travel;
		Status.Phase = bCarryNavigationLiftPending
			? TEXT("navigation_low") : TEXT("carry");
		// Keep the lift pose for the phase-change frame. The first travel tick
		// installs the gait and blends from the fully evaluated pose.
		bCarryTravelAnimationSwitchPending = true;
	}
	else
	{
		CarryPhase = ECarryPhase::Hold;
		Status.Phase = TEXT("hold");
		RequestCarryPoseBlend(CarryTransitionDurationSeconds);
		if (!LoadCarryAnimation(CarrySpec.IdleAnimationAsset, true))
		{
			Fail(TEXT("Carry idle animation became unavailable"));
		}
	}
}

void UHumanoidInteractionComponent::TickCarryGlobalTravel(const float DeltaTime)
{
	AActor* Owner = GetOwner();
	AActor* Carried = Target;
	USkeletalMeshComponent* Mesh = GetMesh();
	ACharacter* Character = Cast<ACharacter>(Owner);
	if (!Owner || !IsValid(Carried) || !Mesh || !Character)
	{
		Fail(TEXT("Global carry navigation context became unavailable"));
		return;
	}
	if (CarryPhaseElapsedSeconds <= CarryTransitionDurationSeconds + DeltaTime)
	{
		const float HeightLinearAlpha = CarryTransitionDurationSeconds
			> KINDA_SMALL_NUMBER
			? FMath::Clamp(CarryPhaseElapsedSeconds
				/ CarryTransitionDurationSeconds, 0.0f, 1.0f)
			: 1.0f;
		const float HeightAlpha = FMath::InterpEaseInOut(
			0.0f, 1.0f, HeightLinearAlpha, 2.0f);
		Mesh->SetRelativeLocation(FMath::Lerp(
			CarryTravelStartMeshRelativeLocation,
			InitialMeshRelativeLocation, HeightAlpha));
		CarryGroundAlignmentOffsetCm = Mesh->GetRelativeLocation().Z
			- InitialMeshRelativeLocation.Z;
	}
	if (bCarryTravelAnimationSwitchPending)
	{
		bCarryTravelAnimationSwitchPending = false;
		// Blend root/pelvis translation as part of the pose. The specialized
		// "preserve root" mode takes translation immediately from the target clip,
		// which moves both shoulders even while the blend alpha is still zero.
		InteractionAnimInstance->SetPreserveRootBonesDuringBlend(false);
		RequestCarryPoseBlend(CarryTransitionDurationSeconds);
		if (!LoadCarryAnimation(CarrySpec.WalkAnimationAsset,
			CarrySpec.bLoopWalkAnimation))
		{
			Fail(TEXT("Carry walk animation became unavailable"));
			return;
		}
		InteractionAnimInstance->SetPosition(0.0f, false);
		bCarryLoopBlendArmed = false;
		CarryPreviousAnimationTimeSeconds = 0.0f;
		if (CarrySpec.WalkAnimationReferenceSpeedCmPerSecond > KINDA_SMALL_NUMBER)
		{
			const float PlayRate = FMath::Clamp(
				CarrySpec.SpeedCmPerSecond
					/ CarrySpec.WalkAnimationReferenceSpeedCmPerSecond,
				0.5f, 2.5f);
			InteractionAnimInstance->SetPlayRate(PlayRate);
			Status.AnimationPlayRate = PlayRate;
		}
	}
	const FVector ObjectBefore = GetCarryGuideLocation();
	const FVector ActorNow = Character->GetActorLocation();
	if (IsPhysicalCarry())
	{
		CarryGuideTransform.SetRotation(Character->GetActorQuat()
			* CarryGuideRotationInOwnerSpace);
	}
	else
	{
		// The carry torso turns with the navigation capsule. Keep the
		// non-physical prop in the same owner-relative orientation so its stored
		// local grip points rotate with the wrists rather than drifting sideways.
		SetCarryGuideRotation((Character->GetActorQuat()
			* CarryGuideRotationInOwnerSpace).Rotator());
	}
	FVector Remaining = CarryNavigationGoal - ActorNow;
	Remaining.Z = 0.0f;
	const float Distance = Remaining.Size();
	const float ActorStep = FVector::Dist2D(
		CarryNavigationPreviousActorLocation, ActorNow);
	CarryNavigationPreviousActorLocation = ActorNow;
	Status.HumanoidSpeedCmPerSecond = DeltaTime > KINDA_SMALL_NUMBER
		? ActorStep / DeltaTime : 0.0f;
	Status.RequestedProfileSpeedCmPerSecond = CarrySpec.SpeedCmPerSecond;
	Status.RequestedTravelCm += CarrySpec.SpeedCmPerSecond * DeltaTime;
	Status.ActualTravelCm += ActorStep;
	Status.CarryPostureAlpha = CarryReachPostureAlpha
		* (1.0f - CarryTravelWalkBlendAlpha);
	FVector HighAnchor = GetCarryTravelAnchorLocation();
	// Widen the carried object's forward clearance during the last approach,
	// while the character is still walking. The final turn then rotates an
	// already-clear prop around the torso instead of dragging it across it.
	if (!bCarryNavigationLiftPending
		&& !CarrySpec.bPickupAnimationContainsLift && !CarryPlaceSequence)
	{
		const float FinalForwardCm = FVector::Dist2D(
			CarryNavigationGoal, CarrySpec.Destination);
		const float ApproachAlpha = FMath::SmoothStep(0.0f, 1.0f,
			FMath::Clamp((120.0f - Distance) / 120.0f, 0.0f, 1.0f));
		const float ExtraForwardCm = FMath::Max(0.0f,
			FinalForwardCm - CarrySpec.CarryForwardCm) * ApproachAlpha;
		HighAnchor += Owner->GetActorForwardVector().GetSafeNormal2D()
			* ExtraForwardCm;
	}
	FVector Desired = HighAnchor;
	if (bCarryNavigationLiftPending)
	{
		const FVector LowAnchor = ActorNow + Character->GetActorTransform()
			.TransformVectorNoScale(CarryNavigationObjectOffset);
		FVector VerticalGoal = ObjectBefore;
		VerticalGoal.Z = HighAnchor.Z;
		if (!bCarryNavigationLiftActive
			&& IsCarryObjectPathClear(ObjectBefore, VerticalGoal))
		{
			bCarryNavigationLiftActive = true;
			CarryNavigationLiftElapsedSeconds = 0.0f;
			CarryNavigationLiftStartZ = LowAnchor.Z;
			UE_LOG(LogTemp, Display,
				TEXT("[SimInteraction] carry lift became clear on global route at %s"),
				*ActorNow.ToString());
		}
		if (bCarryNavigationLiftActive)
		{
			CarryNavigationLiftElapsedSeconds += DeltaTime;
			const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f,
				FMath::Clamp(CarryNavigationLiftElapsedSeconds
					/ FMath::Max(CarrySpec.AdjustDurationSeconds, KINDA_SMALL_NUMBER),
					0.0f, 1.0f), 2.0f);
			Desired = FMath::Lerp(LowAnchor, HighAnchor, Alpha);
			Desired.Z = FMath::Lerp(CarryNavigationLiftStartZ,
				HighAnchor.Z, Alpha);
			Status.Phase = TEXT("lift_on_route");
			if (Alpha >= 1.0f - KINDA_SMALL_NUMBER)
			{
				bCarryNavigationLiftPending = false;
				bCarryNavigationLiftActive = false;
				CarryNavigationObjectOffset = Character->GetActorTransform()
					.InverseTransformVectorNoScale(HighAnchor - ActorNow);
				Status.Phase = TEXT("carry");
			}
		}
		else
		{
			Desired = LowAnchor;
			Status.Phase = TEXT("navigation_low");
		}
	}
	else
	{
		Status.Phase = TEXT("carry");
		FVector AnimationOffset = FVector::ZeroVector;
		const FVector PelvisLocal = Owner->GetActorTransform().InverseTransformPosition(
			Mesh->GetBoneLocation(ResolveMeshBone(Mesh, TEXT("pelvis")), EBoneSpaces::WorldSpace));
		if (!bCarryWalkMotionReferenceInitialized)
		{
			CarryWalkPelvisReferenceLocal = PelvisLocal;
			bCarryWalkMotionReferenceInitialized = true;
		}
		else
		{
			const FVector AuthoredDelta = PelvisLocal - CarryWalkPelvisReferenceLocal;
			const float Lateral = FMath::Clamp(
				AuthoredDelta.Y * CarrySpec.AnimationLateralMotionScale,
				-CarrySpec.MaxAnimationLateralOffsetCm,
				CarrySpec.MaxAnimationLateralOffsetCm);
			const float Vertical = FMath::Clamp(
				AuthoredDelta.Z * CarrySpec.AnimationVerticalMotionScale,
				-CarrySpec.MaxAnimationVerticalOffsetCm,
				CarrySpec.MaxAnimationVerticalOffsetCm);
			AnimationOffset = Owner->GetActorRightVector().GetSafeNormal()
				* Lateral + FVector::UpVector * Vertical;
		}
		Desired += AnimationOffset;
		if (CarryTravelHeightOverrideZ > -100000.0f)
		{
			Desired.Z = CarryTravelHeightOverrideZ;
		}
	}
	Status.DestinationRemainingDistanceCm = Distance;
	if (!bCarryNavigationLiftPending
		&& !bCarryNavigationPlacementLiftActive
		&& CarryTravelHeightOverrideZ < -100000.0f)
	{
		const FBox Bounds = Carried->GetComponentsBoundingBox(true);
		const float EarlyDistance = Bounds.IsValid
			? FMath::Max(80.0f, 2.0f * Bounds.GetExtent().Size2D() + 35.0f)
			: 80.0f;
		if (Distance <= EarlyDistance)
		{
			const float GoalZ = CarrySpec.Destination.Z
				+ FMath::Max(CarrySpec.LiftClearanceCm, 2.0f);
			FVector AboveDestination = CarrySpec.Destination;
			AboveDestination.Z = Desired.Z;
			FVector ClearanceGoal = CarrySpec.Destination;
			ClearanceGoal.Z = GoalZ;
			const bool bCanLowerDirectly = Desired.Z > GoalZ + 0.5f
				&& IsCarryObjectPathClear(ObjectBefore, AboveDestination)
				&& IsCarryObjectPathClear(AboveDestination, ClearanceGoal);
			if (!bCanLowerDirectly)
			{
			FVector VerticalGoal = ObjectBefore;
			VerticalGoal.Z = GoalZ;
			if (!IsCarryObjectPathClear(ObjectBefore, VerticalGoal))
			{
				Fail(TEXT("No clearance for pre-placement carry height adjustment"));
				return;
			}
			bCarryNavigationPlacementLiftActive = true;
			CarryNavigationPlacementLiftElapsedSeconds = 0.0f;
			CarryNavigationPlacementLiftStartZ = ObjectBefore.Z;
			if (!CarrySpec.bPickupAnimationContainsLift)
			{
				CarryPlacementBodyLoweringCm = FMath::Clamp(
					(GetCarryAnchorLocation().Z - GoalZ) * 0.65f,
					0.0f, 25.0f);
			}
			}
			else
			{
				// The prop is already above a clear destination. Preserve its
				// carry height and move it over the support during foot settling.
				CarryTravelHeightOverrideZ = Desired.Z;
			}
		}
	}
	if (bCarryNavigationPlacementLiftActive)
	{
		CarryNavigationPlacementLiftElapsedSeconds += DeltaTime;
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f,
			FMath::Clamp(CarryNavigationPlacementLiftElapsedSeconds
				/ FMath::Max(CarrySpec.AdjustDurationSeconds, KINDA_SMALL_NUMBER),
				0.0f, 1.0f), 2.0f);
		const float GoalZ = CarrySpec.Destination.Z
			+ FMath::Max(CarrySpec.LiftClearanceCm, 2.0f);
		Desired.Z = FMath::Lerp(CarryNavigationPlacementLiftStartZ, GoalZ, Alpha);
		CarryPlacementBodyLoweringAlpha = Alpha;
		Status.Phase = TEXT("adjust_placement");
		if (Alpha >= 1.0f - KINDA_SMALL_NUMBER)
		{
			CarryTravelHeightOverrideZ = GoalZ;
			bCarryNavigationPlacementLiftActive = false;
			Status.Phase = TEXT("carry");
		}
	}
	if (!IsCarryObjectPathClear(ObjectBefore, Desired))
	{
		FString PathSummary;
		for (const FVector& Point : CarryNavigationPathPoints)
		{
			PathSummary += Point.ToCompactString() + TEXT(" ");
		}
		StopCarryGlobalMove();
		Fail(FString::Printf(
			TEXT("Carried object collided along the global navigation path: actor=%s object=%s path=%s"),
			*ActorNow.ToCompactString(), *Desired.ToCompactString(),
			*PathSummary));
		return;
	}
	SetCarryGuideLocation(Desired);
	Status.TargetSpeedCmPerSecond = DeltaTime > KINDA_SMALL_NUMBER
		? FVector::Distance(ObjectBefore, Desired) / DeltaTime : 0.0f;
	Status.AnimationTimeSeconds = InteractionAnimInstance->GetCurrentTime();
	// Blend only discontinuous looping clips. Authored seamless gait needs no
	// extra snapshot at its wrap.
	if (bCarryWalkNeedsLoopBlend && CarrySpec.bLoopWalkAnimation && CarryWalkSequence
		&& CarryTransitionDurationSeconds > KINDA_SMALL_NUMBER)
	{
		const float LoopBlendSeconds = FMath::Min(
			CarryTransitionDurationSeconds, 0.18f);
		const float CurrentAnimationTime = Status.AnimationTimeSeconds;
		const float PlayRate = FMath::Max(
			FMath::Abs(InteractionAnimInstance->GetPlayRate()), KINDA_SMALL_NUMBER);
		const float ClipLength = CarryWalkSequence->GetPlayLength();
		const bool bWrapped = CurrentAnimationTime + KINDA_SMALL_NUMBER
			< CarryPreviousAnimationTimeSeconds;
		if (bWrapped)
		{
			// The request made just before the wrap keeps the cached final pose as
			// the source while the restarted clip advances under it. Re-arm only
			// after observing the wrap so each cycle receives exactly one blend.
			bCarryLoopBlendArmed = false;
			UE_LOG(LogTemp, Verbose,
				TEXT("[SimInteraction] carry loop wrapped at %.3f s"),
				CurrentAnimationTime);
		}
		const float TimeToWrapSeconds =
			(ClipLength - CurrentAnimationTime) / PlayRate;
		if (!bCarryLoopBlendArmed
			&& TimeToWrapSeconds <= FMath::Max(2.0f * DeltaTime, 0.06f))
		{
			// Smooth the source-pose discontinuity for G1 as well. Contact IK is
			// evaluated after the pose blend, so both wrists remain task-space pinned.
			RequestCarryPoseBlend(LoopBlendSeconds);
			bCarryLoopBlendArmed = true;
			UE_LOG(LogTemp, Display,
				TEXT("[SimInteraction] carry loop seam blend armed: remaining=%.3f s blend=%.3f s"),
				TimeToWrapSeconds, LoopBlendSeconds);
		}
		CarryPreviousAnimationTimeSeconds = CurrentAnimationTime;
	}

	AAIController* Controller = Cast<AAIController>(Character->GetController());
	UPathFollowingComponent* Following = Controller
		? Controller->GetPathFollowingComponent() : nullptr;
	if ((Distance <= CarrySpec.DestinationToleranceCm
		|| bCarryPlacementStanceAdjusting)
		&& !bCarryNavigationPlacementLiftActive)
	{
		if (bCarryNavigationLiftPending)
		{
			StopCarryGlobalMove();
			Fail(TEXT("Global carry route ended before a safe lift was found"));
			return;
		}
		// Recast erodes NavMesh around the destination support by the agent
		// radius, although the actual capsule can often stand several centimetres
		// closer without collision. Finish that short approach with a swept move.
		// This keeps fixed-length arms within reach instead of stretching them or
		// moving the requested drop point away from its support.
		FVector PlacementRemaining = CarryPhysicalPlacementGoal
			- Character->GetActorLocation();
		PlacementRemaining.Z = 0.0f;
		const float PlacementDistance = PlacementRemaining.Size();
		if (PlacementDistance > 1.0f)
		{
			bCarryPlacementStanceAdjusting = true;
			if (Controller) Controller->StopMovement();
			const FVector BeforeAdjustment = Character->GetActorLocation();
			const float Step = FMath::Min(
				FMath::Max(CarrySpec.SpeedCmPerSecond, 20.0f) * DeltaTime,
				PlacementDistance);
			FHitResult Hit;
			Character->SetActorLocation(
				BeforeAdjustment + PlacementRemaining.GetSafeNormal() * Step,
				true, &Hit, ETeleportType::None);
			const FVector Adjustment = Character->GetActorLocation()
				- BeforeAdjustment;
			if (Adjustment.Size2D() <= KINDA_SMALL_NUMBER)
			{
				// Reaching the actual support collision is a valid final stance as
				// long as the character advanced beyond the conservative NavMesh edge.
				if (FVector::Dist2D(BeforeAdjustment, CarryNavigationGoal) < 5.0f)
				{
					StopCarryGlobalMove();
					Fail(TEXT("Physical carry placement stance is collision-blocked"));
					return;
				}
				CarryPhysicalPlacementGoal = BeforeAdjustment;
			}
			else
			{
				FVector AdjustedObject = GetCarryGuideLocation() + Adjustment;
				if (!IsCarryObjectPathClear(GetCarryGuideLocation(), AdjustedObject))
				{
					StopCarryGlobalMove();
					Fail(TEXT("Carried object is blocked during final stance adjustment"));
					return;
				}
				SetCarryGuideLocation(AdjustedObject);
				CarryNavigationPreviousActorLocation = Character->GetActorLocation();
				Status.Phase = TEXT("adjust_placement_stance");
				Status.DestinationRemainingDistanceCm = PlacementDistance;
				return;
			}
		}
		StopCarryGlobalMove();
		Status.bDestinationReached = true;
		CarryDropLocation = CarrySpec.Destination;
		BeginCarryLowering();
	}
	else if (!bCarryNavigationPlacementLiftActive
		&& !bCarryPlacementStanceAdjusting
		&& bCarryNavigationMoveRequested && Following
		&& Following->GetStatus() == EPathFollowingStatus::Idle)
	{
		StopCarryGlobalMove();
		Fail(TEXT("Global carry navigation stopped before destination"));
	}
}

FVector UHumanoidInteractionComponent::GetAuthoredCarryObjectLocation() const
{
	const USkeletalMeshComponent* Mesh = GetMesh();
	if (!Mesh || !IsValid(Target)) return GetCarryAnchorLocation();
	const FBox Bounds = Target->GetComponentsBoundingBox(true);
	if (!Bounds.IsValid) return GetCarryAnchorLocation();
	const FVector Extent = Bounds.GetExtent();
	const FVector Forward = GetCarryHoldForward();
	const FVector Right = FVector::CrossProduct(FVector::UpVector, Forward).GetSafeNormal();
	const float HalfDepth = FMath::Abs(Forward.X) * Extent.X
		+ FMath::Abs(Forward.Y) * Extent.Y + FMath::Abs(Forward.Z) * Extent.Z;
	const FVector WristMidpoint = 0.5f * (
		Mesh->GetBoneLocation(LeftWrist, EBoneSpaces::WorldSpace)
		+ Mesh->GetBoneLocation(RightWrist, EBoneSpaces::WorldSpace));
	FVector Center = WristMidpoint;
	if (CarrySpec.HoldDirection == ECarryHoldDirection::Side)
	{
		Center += Forward * HalfDepth;
	}
	if (CarrySpec.HoldDirection == ECarryHoldDirection::Bottom)
	{
		Center.Z += Extent.Z;
	}
	else
	{
		const float GripHeight = CarryResolvedSideGripHeightCm >= 0.0f
			? CarryResolvedSideGripHeightCm : Extent.Z * 0.5f;
		Center.Z += Extent.Z - GripHeight;
	}
	return Center;
}

FHumanoidInteractionStatus UHumanoidInteractionComponent::GetStatus() const
{
	FHumanoidInteractionStatus Result = Status;
	USkeletalMeshComponent* Mesh = GetMesh();
	if (Mesh && InteractionAnimInstance)
	{
		const FVector Shoulders[2] = {
			Mesh->GetSocketLocation(LeftShoulder),
			Mesh->GetSocketLocation(RightShoulder)};
		const FVector Elbows[2] = {
			Mesh->GetSocketLocation(LeftElbow),
			Mesh->GetSocketLocation(RightElbow)};
		const FVector Wrists[2] = {
			Mesh->GetSocketLocation(LeftWrist),
			Mesh->GetSocketLocation(RightWrist)};
		float InteriorDegrees[2] = {0.0f, 0.0f};
		for (int32 Hand = 0; Hand < 2; ++Hand)
		{
			const FVector ToShoulder = (Shoulders[Hand] - Elbows[Hand]).GetSafeNormal();
			const FVector ToWrist = (Wrists[Hand] - Elbows[Hand]).GetSafeNormal();
			if (!ToShoulder.IsNearlyZero() && !ToWrist.IsNearlyZero())
			{
				InteriorDegrees[Hand] = FMath::RadiansToDegrees(FMath::Acos(
					FMath::Clamp(FVector::DotProduct(ToShoulder, ToWrist), -1.0f, 1.0f)));
			}
		}
		const FArmJointLimitTelemetry LeftTelemetry =
			InteractionAnimInstance->GetArmJointLimitTelemetry(false);
		const FArmJointLimitTelemetry RightTelemetry =
			InteractionAnimInstance->GetArmJointLimitTelemetry(true);
		Result.LeftElbowInteriorAngleDegrees = InteriorDegrees[0];
		Result.RightElbowInteriorAngleDegrees = InteriorDegrees[1];
		Result.LeftShoulderIKSwingDegrees = LeftTelemetry.ShoulderSwingDegrees;
		Result.RightShoulderIKSwingDegrees = RightTelemetry.ShoulderSwingDegrees;
		Result.LeftElbowIKSwingDegrees = LeftTelemetry.ElbowSwingDegrees;
		Result.RightElbowIKSwingDegrees = RightTelemetry.ElbowSwingDegrees;
		Result.LeftElbowIKTwistDegrees = LeftTelemetry.ElbowTwistDegrees;
		Result.RightElbowIKTwistDegrees = RightTelemetry.ElbowTwistDegrees;
		Result.LeftWristIKSwingDegrees = LeftTelemetry.WristSwingDegrees;
		Result.RightWristIKSwingDegrees = RightTelemetry.WristSwingDegrees;
		Result.LeftWristIKTwistDegrees = LeftTelemetry.WristTwistDegrees;
		Result.RightWristIKTwistDegrees = RightTelemetry.WristTwistDegrees;
		Result.bLeftArmJointLimitActive = LeftTelemetry.bLimitActive;
		Result.bRightArmJointLimitActive = RightTelemetry.bLimitActive;
	}
	if (!bCarryInteraction || !Mesh || !IsValid(Target) || !bCarrySurfaceContactsValid) return Result;
	// Queries run after the skeletal tick: compare the evaluated wrists against
	// the prop from the SAME frame. TickCarry's control feedback intentionally
	// samples the previous pose and includes one frame of commanded object travel.
	const FTransform Prop = Target->GetActorTransform();
	const FVector Contacts[2] = {Prop.TransformPosition(CarrySurfaceLocalPoints[0]),
		Prop.TransformPosition(CarrySurfaceLocalPoints[1])};
	const FVector Normals[2] = {Prop.TransformVectorNoScale(CarrySurfaceLocalNormals[0]).GetSafeNormal(),
		Prop.TransformVectorNoScale(CarrySurfaceLocalNormals[1]).GetSafeNormal()};
	const FVector Targets[2] = {bCarryGripLocalAnchorsValid ? Prop.TransformPosition(CarryLeftGripLocalPoint) : Status.LeftHandTargetWorld,
		bCarryGripLocalAnchorsValid ? Prop.TransformPosition(CarryRightGripLocalPoint) : Status.RightHandTargetWorld};
	const FVector PalmAxes[2] = {LeftPalmAxisInWrist, RightPalmAxisInWrist};
	const FVector FingerAxes[2] = {LeftFingerAxisInWrist, RightFingerAxisInWrist};
	const float PalmOffsets[2] = {CarryLeftPalmCenterOffsetCm, CarryRightPalmCenterOffsetCm};
	float Errors[2], Gaps[2], Angles[2], FingerAngles[2];
	for (int32 Hand = 0; Hand < 2; ++Hand)
	{
		const FTransform Wrist = Mesh->GetSocketTransform(Hand == 0 ? LeftWrist : RightWrist, RTS_World);
		const FVector Palm = Wrist.GetRotation().RotateVector(PalmAxes[Hand]).GetSafeNormal();
		const FVector Finger = Wrist.GetRotation().RotateVector(FingerAxes[Hand]).GetSafeNormal();
		const bool Side = CarrySpec.HoldDirection == ECarryHoldDirection::Side;
		const FVector Skin = Wrist.GetLocation() + Palm * (Side ? FMath::Max(CarrySpec.SidePalmThicknessCm, 2.0f) : 0.5f)
			+ (Side ? FVector::ZeroVector : Finger * PalmOffsets[Hand]);
		Errors[Hand] = FVector::Distance(Wrist.GetLocation(), Targets[Hand]);
		Gaps[Hand] = FVector::DotProduct(Skin - Contacts[Hand], Normals[Hand]);
		Angles[Hand] = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FVector::DotProduct(Palm, -Normals[Hand]), -1.0, 1.0)));
		const FVector ExpectedFinger = Prop.TransformVectorNoScale(CarrySurfaceLocalFingers[Hand]).GetSafeNormal();
		FingerAngles[Hand] = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FVector::DotProduct(Finger, ExpectedFinger), -1.0, 1.0)));
	}
	Result.LeftHandErrorCm = Errors[0]; Result.RightHandErrorCm = Errors[1];
	Result.LeftHandSurfaceClearanceCm = Gaps[0]; Result.RightHandSurfaceClearanceCm = Gaps[1];
	Result.LeftPalmAngleErrorDegrees = Angles[0]; Result.RightPalmAngleErrorDegrees = Angles[1];
	Result.LeftCarryFingerAngleErrorDegrees = FingerAngles[0];
	Result.RightCarryFingerAngleErrorDegrees = FingerAngles[1];
	Result.LeftPalmContactWorld = Contacts[0]; Result.RightPalmContactWorld = Contacts[1];
	Result.CarryPelvisWorld = Mesh->GetSocketLocation(ResolveMeshBone(Mesh, TEXT("pelvis")));
	Result.CarryLeftFootWorld = Mesh->GetSocketLocation(LeftFoot);
	Result.CarryRightFootWorld = Mesh->GetSocketLocation(RightFoot);
	if (InteractionAnimInstance)
	{
		Result.CarryBodyOffsetCm = InteractionAnimInstance->GetCarryBodyOffset();
		const FCarrySkinContactResult Skin = InteractionAnimInstance->GetCarrySkinContact();
		if (Skin.bValid && !IsPhysicalCarry() && CarrySpec.HoldDirection == ECarryHoldDirection::Bottom)
		{
			// Independent readback through UE's skinning implementation: verify
			// the evaluated mesh, not the proxy's own analytical target estimate.
			const FSkeletalMeshRenderData* Render = Mesh->GetSkeletalMeshRenderData();
			FSkinWeightVertexBuffer* Weights = Mesh->GetSkinWeightBuffer(0);
			if (Render && !Render->LODRenderData.IsEmpty() && Weights)
			{
				TArray<FMatrix44f> Matrices;
				TArray<FVector3f> Positions;
				Mesh->CacheRefToLocalMatrices(Matrices);
				USkeletalMeshComponent::ComputeSkinnedPositions(Mesh, Positions, Matrices, Render->LODRenderData[0], *Weights);
				float MinGap[2] = {FLT_MAX, FLT_MAX};
				const FTransform MeshTransform = Mesh->GetComponentTransform();
				for (int32 Hand = 0; Hand < 2; ++Hand)
					for (const int32 Index : Hand == 0 ? LeftHandVertexIndices : RightHandVertexIndices)
						if (Positions.IsValidIndex(Index))
							MinGap[Hand] = FMath::Min(MinGap[Hand], float(FVector::DotProduct(
								MeshTransform.TransformPosition(FVector(Positions[Index])) - Contacts[Hand], Normals[Hand])));
				Result.bUsingSkinnedHandSurface = MinGap[0] != FLT_MAX && MinGap[1] != FLT_MAX;
				Result.LeftHandSurfaceVertexCount = LeftHandVertexIndices.Num();
				Result.RightHandSurfaceVertexCount = RightHandVertexIndices.Num();
				Result.LeftHandSurfaceClearanceCm = MinGap[0];
				Result.RightHandSurfaceClearanceCm = MinGap[1];
				Result.LeftCarryPalmSurfaceClearanceCm = Skin.PalmGapCm[0];
				Result.RightCarryPalmSurfaceClearanceCm = Skin.PalmGapCm[1];
				Result.LeftCarryFingerPadMaxGapCm = Skin.FingerPadMaxGapCm[0];
				Result.RightCarryFingerPadMaxGapCm = Skin.FingerPadMaxGapCm[1];
				Result.LeftHandTargetWorld = MeshTransform.TransformPosition(Skin.WristTargets[0]);
				Result.RightHandTargetWorld = MeshTransform.TransformPosition(Skin.WristTargets[1]);
				Result.LeftHandErrorCm = FVector::Dist(Mesh->GetSocketLocation(LeftWrist), Result.LeftHandTargetWorld);
				Result.RightHandErrorCm = FVector::Dist(Mesh->GetSocketLocation(RightWrist), Result.RightHandTargetWorld);
			}
		}
	}
	return Result;
}

bool UHumanoidInteractionComponent::ComputeCarryHandTargets(
	FVector& OutLeftTarget, FVector& OutRightTarget,
	FVector& OutLeftPalm, FVector& OutRightPalm, FVector& OutLeftFinger, FVector& OutRightFinger)
{
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Owner || !Mesh || !IsValid(Target)) return false;
	const FVector Forward = GetCarryHoldForward();
	const bool bSideHold = CarrySpec.HoldDirection == ECarryHoldDirection::Side;
	if (!bCarrySurfaceContactsValid)
	{
		CarryGrasp::FContacts Contacts;
		if (!CarryGrasp::FindContacts(Target, Owner, Forward, CarrySpec, Contacts)) return false;
		const FTransform Transform = Target->GetActorTransform();
		for (int32 Hand = 0; Hand < 2; ++Hand)
		{
			CarrySurfaceLocalPoints[Hand] = Transform.InverseTransformPosition(Contacts.Points[Hand]);
			CarrySurfaceLocalNormals[Hand] = Transform.InverseTransformVectorNoScale(Contacts.Normals[Hand]);
			// Store the tangent as well as the normal. Reprojecting task forward
			// each frame twists palms on the object and degenerates at a quarter turn.
			FVector Finger = FVector::VectorPlaneProject(Forward, Contacts.Normals[Hand]).GetSafeNormal();
			if (Finger.IsNearlyZero())
				Finger = FVector::VectorPlaneProject(FVector::UpVector, Contacts.Normals[Hand]).GetSafeNormal();
			if (Finger.IsNearlyZero()) return false;
			CarrySurfaceLocalFingers[Hand] = Transform.InverseTransformVectorNoScale(Finger);
		}
		bCarrySurfaceContactsValid = true;
	}
	const FTransform SurfaceTransform = GetCarryGuideTransform();
	FVector LeftContactWorld = SurfaceTransform.TransformPosition(CarrySurfaceLocalPoints[0]);
	FVector RightContactWorld = SurfaceTransform.TransformPosition(CarrySurfaceLocalPoints[1]);
	const FVector LeftNormal = SurfaceTransform.TransformVectorNoScale(CarrySurfaceLocalNormals[0]).GetSafeNormal();
	const FVector RightNormal = SurfaceTransform.TransformVectorNoScale(CarrySurfaceLocalNormals[1]).GetSafeNormal();
	const FVector LeftFinger = SurfaceTransform.TransformVectorNoScale(CarrySurfaceLocalFingers[0]).GetSafeNormal();
	const FVector RightFinger = SurfaceTransform.TransformVectorNoScale(CarrySurfaceLocalFingers[1]).GetSafeNormal();
	const float SkinClearance = 0.5f;
	const float SurfaceClearance = bSideHold
		? FMath::Max(CarrySpec.SidePalmThicknessCm, 2.0f) : SkinClearance;
	// Side carry is the bottom-carry grasp solver with only the supporting
	// surface changed. Keep the same wrist-to-palm-center offset and the same
	// entry-pose contact fitting instead of introducing a second arm trajectory.
	FVector LeftWorld = LeftContactWorld + LeftNormal * SurfaceClearance
		- LeftFinger * CarryLeftPalmCenterOffsetCm;
	FVector RightWorld = RightContactWorld + RightNormal * SurfaceClearance
		- RightFinger * CarryRightPalmCenterOffsetCm;
	if ((bSideHold || IsPhysicalCarry()) && !bCarryGripLocalAnchorsValid)
	{
		// Fit each contact to the nearest point on its selected support face.
		// For bottom carry this preserves Z exactly as before. For side carry it
		// preserves the dominant side-face coordinate and clamps only its two
		// tangential coordinates, so the motion is identical apart from the face.
		const FBox Bounds = Target->GetComponentsBoundingBox(true);
		const auto FitSurfaceContact = [Mesh, &Bounds, SurfaceClearance](
			const FName Wrist, const FVector& Normal, const FVector& Finger,
			const float PalmOffset, FVector& Contact, FVector& WristTarget)
		{
			FVector DesiredContact = Mesh->GetBoneLocation(
				Wrist, EBoneSpaces::WorldSpace)
				- Normal * SurfaceClearance + Finger * PalmOffset;
			const float Margin = 1.0f;
			DesiredContact.X = FMath::Clamp(DesiredContact.X,
				Bounds.Min.X + Margin, Bounds.Max.X - Margin);
			DesiredContact.Y = FMath::Clamp(DesiredContact.Y,
				Bounds.Min.Y + Margin, Bounds.Max.Y - Margin);
			DesiredContact.Z = FMath::Clamp(DesiredContact.Z,
				Bounds.Min.Z + Margin, Bounds.Max.Z - Margin);
			const FVector AbsNormal = Normal.GetAbs();
			if (AbsNormal.X >= AbsNormal.Y && AbsNormal.X >= AbsNormal.Z)
				DesiredContact.X = Contact.X;
			else if (AbsNormal.Y >= AbsNormal.Z)
				DesiredContact.Y = Contact.Y;
			else
				DesiredContact.Z = Contact.Z;
			Contact = DesiredContact;
			WristTarget = Contact + Normal * SurfaceClearance - Finger * PalmOffset;
		};
		FitSurfaceContact(LeftWrist, LeftNormal, LeftFinger,
			CarryLeftPalmCenterOffsetCm, LeftContactWorld, LeftWorld);
		FitSurfaceContact(RightWrist, RightNormal, RightFinger,
			CarryRightPalmCenterOffsetCm, RightContactWorld, RightWorld);
		CarrySurfaceLocalPoints[0] = SurfaceTransform.InverseTransformPosition(
			LeftContactWorld);
		CarrySurfaceLocalPoints[1] = SurfaceTransform.InverseTransformPosition(
			RightContactWorld);
	}
	Status.CarryTargetBottomZCm = 0.5f * (LeftContactWorld.Z + RightContactWorld.Z);
	Status.bCarrySurfaceContactsValid = bCarrySurfaceContactsValid;
	Status.CarryBodyOffsetCm = InteractionAnimInstance->GetCarryBodyOffset();
	// Estimate palm-plane clearance from the actual wrist rotation and calibrated
	// anatomical palm/finger axes. This is not a full skinned-mesh penetration test.
	const auto PalmClearance = [Mesh, bSideHold](FName Wrist, const FVector& FingerAxis,
		const FVector& PalmAxis, float Offset, float Thickness, const FVector& Contact, const FVector& Normal)
	{
		const FTransform WristTransform = Mesh->GetSocketTransform(Wrist, RTS_World);
		const FVector PalmPoint = WristTransform.GetLocation()
			+ WristTransform.GetRotation().RotateVector(PalmAxis) * (bSideHold ? Thickness : 0.5f)
			+ (bSideHold ? FVector::ZeroVector : WristTransform.GetRotation().RotateVector(FingerAxis) * Offset);
		return FVector::DotProduct(PalmPoint - Contact, Normal);
	};
	Status.LeftHandSurfaceClearanceCm = PalmClearance(LeftWrist, LeftFingerAxisInWrist,
		LeftPalmAxisInWrist, CarryLeftPalmCenterOffsetCm, FMath::Max(CarrySpec.SidePalmThicknessCm, 2.0f),
		LeftContactWorld, LeftNormal);
	Status.RightHandSurfaceClearanceCm = PalmClearance(RightWrist, RightFingerAxisInWrist,
		RightPalmAxisInWrist, CarryRightPalmCenterOffsetCm, FMath::Max(CarrySpec.SidePalmThicknessCm, 2.0f),
		RightContactWorld, RightNormal);
	// Detachment ends the load constraint, not the continuity of the hand
	// target. Fade bottom-release IK from the same acquired grip.
	if (bCarryGripLocalAnchorsValid
		&& (Status.bTargetAttached || IsPhysicalCarry()
			|| (!bSideHold && CarryPhase == ECarryPhase::Release)))
	{
		const FTransform PropTransform = GetCarryGuideTransform();
		LeftWorld = PropTransform.TransformPosition(CarryLeftGripLocalPoint);
		RightWorld = PropTransform.TransformPosition(CarryRightGripLocalPoint);
		LeftContactWorld = PropTransform.TransformPosition(
			CarryLeftContactLocalPoint);
		RightContactWorld = PropTransform.TransformPosition(
			CarryRightContactLocalPoint);
	}
	// The component prepares this frame's IK targets before the skeletal mesh is
	// evaluated. Measure the wrists against the targets consumed by the previous
	// evaluation; comparing old wrists with the new moving targets reports one
	// frame of object/locomotion motion as false contact loss.
	const bool bMeasureEvaluatedTargets = Status.bTargetAttached;
	const FVector EvaluatedLeftTargetWorld = bMeasureEvaluatedTargets
		? Status.LeftHandTargetWorld : LeftWorld;
	const FVector EvaluatedRightTargetWorld = bMeasureEvaluatedTargets
		? Status.RightHandTargetWorld : RightWorld;
	Status.LeftHandTargetWorld = LeftWorld;
	Status.RightHandTargetWorld = RightWorld;
	Status.LeftPalmContactWorld = LeftContactWorld;
	Status.RightPalmContactWorld = RightContactWorld;
	Status.CarryContactDepthOffsetCm = 0.0f;
	const FTransform ComponentTransform = Mesh->GetComponentTransform();
	OutLeftTarget = ComponentTransform.InverseTransformPosition(LeftWorld);
	OutRightTarget = ComponentTransform.InverseTransformPosition(RightWorld);
	OutLeftPalm = ComponentTransform.InverseTransformVectorNoScale(-LeftNormal).GetSafeNormal();
	OutRightPalm = ComponentTransform.InverseTransformVectorNoScale(-RightNormal).GetSafeNormal();
	OutLeftFinger = ComponentTransform.InverseTransformVectorNoScale(LeftFinger).GetSafeNormal();
	OutRightFinger = ComponentTransform.InverseTransformVectorNoScale(RightFinger).GetSafeNormal();
	Status.LeftHandErrorCm = FVector::Distance(
		Mesh->GetBoneLocation(LeftWrist, EBoneSpaces::WorldSpace),
		EvaluatedLeftTargetWorld);
	Status.RightHandErrorCm = FVector::Distance(
		Mesh->GetBoneLocation(RightWrist, EBoneSpaces::WorldSpace),
		EvaluatedRightTargetWorld);
	if (CarrySpec.bDrawDebug && GetWorld())
	{
		DrawDebugSphere(GetWorld(), LeftWorld, 3.0f, 8, FColor::Green, false, 0.0f);
		DrawDebugSphere(GetWorld(), RightWorld, 3.0f, 8, FColor::Green, false, 0.0f);
		DrawDebugSphere(GetWorld(), LeftContactWorld, 2.5f, 8,
			FColor::Orange, false, 0.0f);
		DrawDebugSphere(GetWorld(), RightContactWorld, 2.5f, 8,
			FColor::Orange, false, 0.0f);
		DrawDebugLine(GetWorld(), LeftWorld, LeftContactWorld,
			FColor::Yellow, false, 0.0f, 0, 1.0f);
		DrawDebugLine(GetWorld(), RightWorld, RightContactWorld,
			FColor::Yellow, false, 0.0f, 0, 1.0f);
		DrawDebugLine(GetWorld(), LeftWorld, RightWorld, FColor::Cyan, false, 0.0f, 0, 1.5f);
	}
	return true;
}

void UHumanoidInteractionComponent::BeginCarryLowering()
{
	if (!bCarryInteraction || !IsValid(Target)
		|| CarryPhase == ECarryPhase::SettleFeet
		|| CarryPhase == ECarryPhase::Lower) return;
	CarryLowerStartTransform = GetCarryGuideTransform();
	CarryPlacementStartActorYaw = GetOwner()->GetActorRotation().Yaw;
	const FVector ObjectNow = CarryLowerStartTransform.GetLocation();
	const float ClearanceZ = CarryDropLocation.Z
		+ FMath::Max(CarrySpec.LiftClearanceCm, 2.0f);
	FVector AboveDestination = CarryDropLocation;
	AboveDestination.Z = ObjectNow.Z;
	FVector ClearanceGoal = CarryDropLocation;
	ClearanceGoal.Z = ClearanceZ;
	bCarryDirectVerticalPlacement = ObjectNow.Z > ClearanceZ + 0.5f
		&& IsCarryObjectPathClear(ObjectNow, AboveDestination)
		&& IsCarryObjectPathClear(AboveDestination, ClearanceGoal);
	const FVector OwnerPosition = GetOwner()->GetActorLocation();
	const float HeldRadius = FVector::Dist2D(ObjectNow, OwnerPosition);
	FVector LowForwardStage = OwnerPosition
		+ CarryTaskForward.GetSafeNormal2D() * HeldRadius;
	LowForwardStage.Z = ClearanceZ;
	CarryPlacementSettleTargetLocation = bCarryDirectVerticalPlacement
		? AboveDestination : LowForwardStage;
	if (!IsCarryObjectPathClear(ObjectNow, CarryPlacementSettleTargetLocation))
	{
		Fail(TEXT("No clearance to stage carry object for placement"));
		return;
	}
	// Classify by the requested support height relative to the character, not
	// by whether the carried box moves a few centimetres up or down. A chest
	// shelf can be slightly below the current carry anchor and still requires
	// an upright placement rather than the ground-placement crouch.
	const float OwnerOriginZ = GetOwner() ? GetOwner()->GetActorLocation().Z : 0.0f;
	const USkeletalMeshComponent* Mesh = GetMesh();
	const FBox TargetBounds = Target->GetComponentsBoundingBox(true);
	const float BoxHalfHeightCm = TargetBounds.IsValid
		? TargetBounds.GetExtent().Z : 0.0f;
	const float FootGroundZ = Mesh
		? FMath::Min(Mesh->GetBoneLocation(LeftAnkle, EBoneSpaces::WorldSpace).Z,
			Mesh->GetBoneLocation(RightAnkle, EBoneSpaces::WorldSpace).Z)
			- CarryGroundContactHeightCm
		: OwnerOriginZ - 90.0f;
	bCarryElevatedPlacement = CarryDropLocation.Z - BoxHalfHeightCm
		> FootGroundZ + 20.0f;
	// A bottom grip follows the object's underside. Using its centre height
	// classified a chest-high shelf as upright even when its grip was well
	// below the shoulder and the straight arm could not reach it.
	const float GripHeightCm = CarrySpec.HoldDirection == ECarryHoldDirection::Bottom
		? CarryDropLocation.Z - BoxHalfHeightCm
		: CarryDropLocation.Z - BoxHalfHeightCm
			+ FMath::Max(CarryResolvedSideGripHeightCm, 0.0f);
	const float RelativePlacementHeightCm = GripHeightCm - FootGroundZ;
	const float HeightDrivenCrouch = FMath::Clamp(FMath::GetRangePct(
		110.0f, 70.0f, RelativePlacementHeightCm), 0.0f, 1.0f);
	CarryPlacementPostureTargetAlpha = CarrySpec.MaxPlacementCrouchAlpha
		* HeightDrivenCrouch;
	CarryPlacementProgressAlpha = 0.0f;
	CarryPlacementBodyLoweringTargetCm = CarryPlacementBodyLoweringCm
		* CarryPlacementBodyLoweringAlpha;
	bCarryPlacementUsesPickupPose = false;
	if (GetOwner())
	{
		// Travel and placement share one authoritative stopping position.
		// Re-solving stance from the old wrist offset here moved the humanoid
		// past or sideways from the path endpoint immediately before release.
		const FVector DesiredStandLocation = CarrySpec.bUseDestination
			? CarryPhysicalPlacementGoal
			: CarryDropLocation - CarryTaskForward * CarrySpec.CarryForwardCm;
		FVector StanceDelta =
			DesiredStandLocation - GetOwner()->GetActorLocation();
		StanceDelta.Z = 0.0f;
		if (CarrySpec.bUseDestination
			&& StanceDelta.Size2D() > CarrySpec.DestinationToleranceCm + 1.0f)
		{
			Fail(TEXT("carry did not reach its capsule-clear placement stand point"));
			return;
		}
	}
	// Stop on a planted carry-idle pose before lowering. A looping walk can end
	// with one foot extended into the destination support; reusing that frame
	// as the manual placement blend source freezes the bad stance throughout
	// put-down. The object and both IK grips stay fixed during this settle.
	CarryPhase = ECarryPhase::SettleFeet;
	CarryPhaseElapsedSeconds = 0.0f;
	Status.Phase = TEXT("settle_feet");
	Status.HumanoidSpeedCmPerSecond = 0.0f;
	Status.RequestedProfileSpeedCmPerSecond = 0.0f;
	if (!InteractionAnimInstance)
	{
		Fail(TEXT("Carry placement animation instance became unavailable"));
		return;
	}
	RequestCarryPoseBlend(
		FMath::Max(CarryTransitionDurationSeconds, 0.25f));
	if (!LoadCarryAnimation(CarrySpec.IdleAnimationAsset, false))
	{
		Fail(TEXT("Carry idle stance became unavailable before placement"));
		return;
	}
	InteractionAnimInstance->SetPosition(0.0f, false);
	InteractionAnimInstance->SetPlaying(false);
	bCarryLowerPosePending = false;
}

void UHumanoidInteractionComponent::FinishCarry()
{
	PrimaryComponentTick.TickGroup = TG_PrePhysics;
	if (ACharacter* Character = Cast<ACharacter>(GetOwner()))
	{
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
		{
			PrimaryComponentTick.RemovePrerequisite(
				Movement, Movement->PrimaryComponentTick);
		}
	}
	RestoreInteractionMode();
	if (InteractionAnimInstance)
	{
		InteractionAnimInstance->ClearInteractionTargets();
		InteractionAnimInstance->StopAnim();
	}
	if (USkeletalMeshComponent* Mesh = GetMesh())
	{
		Mesh->PrimaryComponentTick.RemovePrerequisite(this, PrimaryComponentTick);
		Mesh->RefreshBoneTransforms();
		if (bForcedPoseTick)
		{
			Mesh->VisibilityBasedAnimTickOption =
				static_cast<EVisibilityBasedAnimTickOption>(SavedVisibilityBasedAnimTickOption);
		}
	}
	bForcedPoseTick = false;
	Status.State = EHumanoidInteractionState::Stopped;
	Status.Phase = TEXT("complete");
	Status.bAnimationFinished = true;
	Status.bDestinationReached = CarrySpec.bUseDestination;
	Status.DestinationRemainingDistanceCm = 0.0f;
	Status.HumanoidSpeedCmPerSecond = 0.0f;
	Status.TargetSpeedCmPerSecond = 0.0f;
	Status.LeftHandErrorCm = 0.0f;
	Status.RightHandErrorCm = 0.0f;
	bCarryInteraction = false;
	CarryPhase = ECarryPhase::None;
	bCarryElevatedPlacement = false;
	bCarryLowerPosePending = false;
	InteractionAnimInstance = nullptr;
	CarryPickupSequence = nullptr;
	CarryIdleSequence = nullptr;
	CarryWalkSequence = nullptr;
	Target = nullptr;
	SetComponentTickEnabled(false);
}

void UHumanoidInteractionComponent::UpdateCarryGroundAlignment(
	const float DeltaTime, const bool bSnap, const bool bCalibrateContactHeight)
{
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	UWorld* World = Owner ? Owner->GetWorld() : nullptr;
	if (!Owner || !Mesh || !World)
	{
		return;
	}
	// See BeginCarryTravel: do not apply a standing-pose foot correction to the
	// authored G1 locomotion clip.  Calibration before the interaction remains
	// enabled, so pickup and placement still begin from a verified ground height.
	if (CarryWalkSequence && CarryPhase == ECarryPhase::Travel
		&& !bCalibrateContactHeight)
	{
		return;
	}

	// Carry is a grounded interaction. Unlike an action played through
	// AnimActionComponent, its native anim instance bypasses ApplyNativeFootContact.
	// Track the lower support foot and translate only the skeletal mesh vertically;
	// the actor/root trajectory and the carried object's authored bob remain intact.
	bool bFoundSupport = false;
	float BestCorrectionCm = -TNumericLimits<float>::Max();
	float LowestJointHeightCm = TNumericLimits<float>::Max();
	for (const FName FootName : {LeftFoot.IsNone() ? LeftAnkle : LeftFoot, RightFoot.IsNone() ? RightAnkle : RightFoot})
	{
		if (FootName.IsNone())
		{
			continue;
		}

		const FVector FootWorld = Mesh->GetBoneLocation(
			FootName, EBoneSpaces::WorldSpace);
		FCollisionQueryParams Params(SCENE_QUERY_STAT(SimCarryGroundAlignment), true);
		Params.AddIgnoredActor(Owner);
		if (IsValid(Target))
		{
			Params.AddIgnoredActor(Target);
		}
		Params.bTraceComplex = true;
		FHitResult Hit;
		const FVector TraceStart = FootWorld + FVector::UpVector * 35.0f;
		const FVector TraceEnd = FootWorld - FVector::UpVector * 120.0f;
		if (!World->LineTraceSingleByChannel(
				Hit, TraceStart, TraceEnd, ECC_Visibility, Params)
			|| Hit.ImpactNormal.Z < 0.7f)
		{
			continue;
		}

		// Match the contact convention already validated by AnimActionComponent.
		// A foot more than 25 cm above the floor is treated as a swing foot, so it
		// cannot pull the whole body downward during the carry walk cycle.
		const float JointHeightCm = FootWorld.Z - Hit.ImpactPoint.Z;
		LowestJointHeightCm = FMath::Min(LowestJointHeightCm, JointHeightCm);
		const float ClearanceCm = JointHeightCm - CarryGroundContactHeightCm;
		if (ClearanceCm > 25.0f)
		{
			continue;
		}
		BestCorrectionCm = FMath::Max(BestCorrectionCm, -ClearanceCm);
		bFoundSupport = true;
	}
	if (!bFoundSupport)
	{
		return;
	}
	if (bCalibrateContactHeight)
	{
		// Reject implausible samples but retain enough range for thick footwear.
		CarryGroundContactHeightCm = FMath::Clamp(LowestJointHeightCm, 1.5f, 15.0f);
		bCarryGroundContactHeightInitialized = true;
		return;
	}

	const float EntryGroundSpeedCmPerSecond = 30.0f
		/ FMath::Max(CarryTransitionDurationSeconds, 0.1f);
	const float MaxStepCm = bSnap ? 30.0f
		: FMath::Max(DeltaTime, 0.0f)
			* ((CarryPhase == ECarryPhase::Reach
				&& CarryEntryTransitionRemainingSeconds > KINDA_SMALL_NUMBER)
				? FMath::Min(240.0f, EntryGroundSpeedCmPerSecond) : 240.0f);
	const float AppliedCorrectionCm = FMath::Clamp(
		BestCorrectionCm, -MaxStepCm, MaxStepCm);
	if (FMath::Abs(AppliedCorrectionCm) >= 0.05f)
	{
		CarryGroundAlignmentOffsetCm = FMath::Clamp(
			CarryGroundAlignmentOffsetCm + AppliedCorrectionCm, -30.0f, 30.0f);
		Mesh->SetRelativeLocation(InitialMeshRelativeLocation
			+ FVector::UpVector * CarryGroundAlignmentOffsetCm);
	}
}

void UHumanoidInteractionComponent::TickCarry(const float DeltaTime)
{
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Owner || !Mesh || !IsValid(Target) || !InteractionAnimInstance)
	{
		Fail(TEXT("Carry humanoid, target, or animation instance became unavailable"));
		return;
	}
	CarryPhaseElapsedSeconds += DeltaTime;
	ElapsedSeconds += DeltaTime;
	const FVector TargetBefore = Target->GetActorLocation();
	const bool bEntryTransitionActive = CarryPhase == ECarryPhase::Reach
		&& CarryEntryTransitionRemainingSeconds > KINDA_SMALL_NUMBER;
	if (bEntryTransitionActive)
	{
		CarryEntryTransitionRemainingSeconds = FMath::Max(
			0.0f, CarryEntryTransitionRemainingSeconds - DeltaTime);
		if (CarrySpec.bFaceTarget)
		{
			const float Alpha = 1.0f - CarryEntryTransitionRemainingSeconds
				/ FMath::Max(CarryTransitionDurationSeconds, KINDA_SMALL_NUMBER);
			FRotator Rotation = Owner->GetActorRotation();
			Rotation.Yaw = FMath::Lerp(CarryEntryStartActorYawDegrees,
				CarryEntryStartActorYawDegrees + FMath::FindDeltaAngleDegrees(
					CarryEntryStartActorYawDegrees,
					CarryTaskForward.Rotation().Yaw),
				FMath::InterpEaseInOut(0.0f, 1.0f, Alpha, 2.0f));
			Owner->SetActorRotation(Rotation);
		}
		Status.Phase = TEXT("transition");
	}
	if (CarrySpec.bDrawDebug && GetWorld())
	{
		const FVector Origin = Owner->GetActorLocation() + FVector::UpVector * 8.0f;
		const FVector ActorForward = Owner->GetActorForwardVector().GetSafeNormal2D();
		const FVector DesiredStandLocation = CarrySpec.Destination
			- CarryTaskForward * CarrySpec.CarryForwardCm;
		// Red: actor component forward. Green: stable task/carry forward.
		DrawDebugDirectionalArrow(GetWorld(), Origin, Origin + ActorForward * 85.0f,
			14.0f, FColor::Red, false, 0.0f, 0, 3.0f);
		DrawDebugDirectionalArrow(GetWorld(), Origin + FVector::UpVector * 5.0f,
			Origin + FVector::UpVector * 5.0f + CarryTaskForward * 85.0f,
			14.0f, FColor::Green, false, 0.0f, 0, 3.0f);
		// Draw the evaluated arm chains after animation/IK. These lines remain
		// visible through the carried object and make an elbow hemisphere flip
		// distinguishable from a wrist or forearm roll.
		const FVector LeftShoulderWorld = Mesh->GetBoneLocation(
			LeftShoulder, EBoneSpaces::WorldSpace);
		const FVector LeftElbowWorld = Mesh->GetBoneLocation(
			LeftElbow, EBoneSpaces::WorldSpace);
		const FVector LeftWristWorld = Mesh->GetBoneLocation(
			LeftWrist, EBoneSpaces::WorldSpace);
		const FVector RightShoulderWorld = Mesh->GetBoneLocation(
			RightShoulder, EBoneSpaces::WorldSpace);
		const FVector RightElbowWorld = Mesh->GetBoneLocation(
			RightElbow, EBoneSpaces::WorldSpace);
		const FVector RightWristWorld = Mesh->GetBoneLocation(
			RightWrist, EBoneSpaces::WorldSpace);
		DrawDebugLine(GetWorld(), LeftShoulderWorld, LeftElbowWorld,
			FColor::Yellow, false, 0.0f, 0, 4.0f);
		DrawDebugLine(GetWorld(), LeftElbowWorld, LeftWristWorld,
			FColor::Orange, false, 0.0f, 0, 4.0f);
		DrawDebugLine(GetWorld(), RightShoulderWorld, RightElbowWorld,
			FColor::Blue, false, 0.0f, 0, 4.0f);
		DrawDebugLine(GetWorld(), RightElbowWorld, RightWristWorld,
			FColor::Magenta, false, 0.0f, 0, 4.0f);
		DrawDebugSphere(GetWorld(), LeftElbowWorld, 4.0f, 10,
			FColor::Orange, false, 0.0f, 0, 2.0f);
		DrawDebugSphere(GetWorld(), RightElbowWorld, 4.0f, 10,
			FColor::Magenta, false, 0.0f, 0, 2.0f);
		if (CarrySpec.bUseDestination)
		{
			for (int32 PointIndex = 1; PointIndex < CarryNavigationPathPoints.Num(); ++PointIndex)
			{
				DrawDebugLine(GetWorld(),
					CarryNavigationPathPoints[PointIndex - 1] + FVector::UpVector * 6.0f,
					CarryNavigationPathPoints[PointIndex] + FVector::UpVector * 6.0f,
					FColor::Blue, false, 0.0f, 0, 4.0f);
			}
			// Yellow: requested object target. Magenta: humanoid stand point that
			// keeps that target CarryForwardCm in front of the actor.
			DrawDebugSphere(GetWorld(), CarrySpec.Destination, 8.0f, 12,
				FColor::Yellow, false, 0.0f, 0, 2.5f);
			DrawDebugSphere(GetWorld(), DesiredStandLocation, 8.0f, 12,
				FColor::Magenta, false, 0.0f, 0, 2.5f);
			DrawDebugLine(GetWorld(), DesiredStandLocation, CarrySpec.Destination,
				FColor::Cyan, false, 0.0f, 0, 2.0f);
		}
	}
	if (CarryPhase == ECarryPhase::Reach && !bEntryTransitionActive
		&& !bCarryReachBlendInitialized)
	{
		Status.Phase = TEXT("reach");
		FPoseSnapshot ReachSourcePose;
		Mesh->SnapshotPose(ReachSourcePose);
		InteractionAnimInstance->RequestManualPoseBlendFromSnapshot(
			ReachSourcePose, 0.0f, true);
		if (!LoadCarryAnimation(CarrySpec.PickupAnimationAsset, false))
		{
			Fail(TEXT("Carry crouch pose became unavailable during height-driven reach"));
			return;
		}
		InteractionAnimInstance->SetPosition(
			CarrySpec.bPickupAnimationContainsLift
				? 0.0f : CarryPickupSequence->GetPlayLength(), false);
		if (CarrySpec.bPickupAnimationContainsLift)
		{
			// A full authored pickup starts before contact: play the approach
			// while the prop remains fixed, let the simultaneous two-hand gate
			// take ownership at contact, then continue the same clip through Lift.
			// Freezing frame zero only works for game clips authored with both
			// hands already on the object and rejects valid mocap pickups.
			InteractionAnimInstance->SetPlayRate(
				CarryPickupSequence->GetPlayLength()
				/ FMath::Max(CarrySpec.LiftDurationSeconds, KINDA_SMALL_NUMBER));
			InteractionAnimInstance->SetPlaying(true);
		}
		else
		{
			InteractionAnimInstance->SetPlaying(false);
		}
		bCarryReachBlendInitialized = true;
	}

	if (CarryPhase == ECarryPhase::Lift)
	{
		// The two-hand acquisition gate runs before attachment. Wrist telemetry
		// here is from the preceding skeletal evaluation while the box target
		// moves this tick, so it cannot be used as a hard contact-loss gate.
		// The mesh may evaluate its new single-node asset before its proxy has
		// consumed a blend requested in the same tick. Arm the blend while the
		// pickup clip is still playing, so the first carry pose is already covered.
		if (CarrySpec.bPickupAnimationContainsLift
			&& !bCarryLiftExitBlendArmed
			&& CarryTransitionDurationSeconds > KINDA_SMALL_NUMBER
			&& CarryPickupSequence
			&& CarryPickupSequence->GetPlayLength()
				- InteractionAnimInstance->GetCurrentTime()
				<= FMath::Max(2.0f * DeltaTime, 0.06f))
		{
			RequestCarryPoseBlend(CarryTransitionDurationSeconds);
			bCarryLiftExitBlendArmed = true;
		}
		const float LiftSeconds = CarrySpec.bPickupAnimationContainsLift
			? CarrySpec.LiftDurationSeconds * CarryLiftClipFraction
			: CarrySpec.LiftDurationSeconds;
		const float LinearAlpha = FMath::Clamp(
			CarryPhaseElapsedSeconds / FMath::Max(LiftSeconds, KINDA_SMALL_NUMBER),
			0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, LinearAlpha, 2.0f);
		const float WalkBlendAlpha = Alpha * CarryTravelWalkBlendAlpha;
		if (!CarrySpec.bPickupAnimationContainsLift)
		{
			InteractionAnimInstance->SetManualPoseBlendAlpha(WalkBlendAlpha);
		}
		Status.CarryPostureAlpha = CarrySpec.bPickupAnimationContainsLift
			? 0.0f : CarryReachPostureAlpha * (1.0f - WalkBlendAlpha);
		FVector LiftEnd = CarryInitialTargetTransform.GetLocation()
			+ FVector::UpVector * CarrySpec.LiftClearanceCm;
		if (CarrySpec.HoldDirection == ECarryHoldDirection::Side)
		{
			// Establish side-carry torso clearance as part of the continuous lift.
			// Deferring this XY move to AdjustPickup lets its obstacle sweep reject
			// the path and enter travel with the original, body-intersecting pickup
			// offset. Moving only XY here preserves the authored vertical lift while
			// ensuring BeginCarryTravel captures the intended clear shoulder offset.
			const FVector SideAnchor = GetCarryAnchorLocation();
			LiftEnd.X = SideAnchor.X;
			LiftEnd.Y = SideAnchor.Y;
		}
		SetCarryGuideLocation(FMath::Lerp(
			CarryInitialTargetTransform.GetLocation(), LiftEnd, Alpha));
		if (Alpha >= 1.0f - KINDA_SMALL_NUMBER)
		{
			CarryPhaseElapsedSeconds = 0.0f;
			CarryAdjustmentStartLocation = GetCarryGuideLocation();
			CarryAdjustmentGoalLocation = GetCarryAnchorLocation();
			InteractionAnimInstance->SetPlaying(false);
			// Decide the lifting order from the box's vertical clearance alone.
			// The person's route around the platform is considered after an
			// unobstructed in-place lift has finished.
			FVector VerticalGoal = CarryAdjustmentStartLocation;
			VerticalGoal.Z = CarryAdjustmentGoalLocation.Z;
			const bool bCanLiftInPlace =
				VerticalGoal.Z > CarryAdjustmentStartLocation.Z
				&& IsCarryObjectPathClear(CarryAdjustmentStartLocation, VerticalGoal);
			if (!bCanLiftInPlace)
			{
				if (CarrySpec.bUseDestination)
					BeginCarryTravel();
				else
					Fail(TEXT("No clearance to lift the held object"));
			}
			else
			{
				CarryAdjustmentGoalLocation = VerticalGoal;
				CarryPhase = ECarryPhase::AdjustPickup;
				Status.Phase = TEXT("adjust_pickup");
				if (CarrySpec.bPickupAnimationContainsLift
					&& CarryAdjustmentGoalLocation.Z > CarryAdjustmentStartLocation.Z
					&& CarryPickupSequence)
				{
					InteractionAnimInstance->SetPlayRate(
						CarryPickupSequence->GetPlayLength()
						/ CarrySpec.LiftDurationSeconds);
					InteractionAnimInstance->SetPlaying(true);
				}
			}
		}
	}
	else if (CarryPhase == ECarryPhase::AdjustPickup)
	{
		Status.CarryPostureAlpha = CarryReachPostureAlpha
			* (1.0f - CarryTravelWalkBlendAlpha);
		const float AdjustSeconds =
			bCarryPostRoutePoseSettle
			? FMath::Max(CarryTransitionDurationSeconds, 0.2f)
			: CarryAdjustmentGoalLocation.Z > CarryAdjustmentStartLocation.Z
			&& CarrySpec.bPickupAnimationContainsLift
			? CarrySpec.LiftDurationSeconds * (1.0f - CarryLiftClipFraction)
			: CarrySpec.AdjustDurationSeconds;
		const float LinearAlpha = FMath::Clamp(
			CarryPhaseElapsedSeconds / FMath::Max(AdjustSeconds, KINDA_SMALL_NUMBER),
			0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, LinearAlpha, 2.0f);
		const FVector Next = FMath::Lerp(
			CarryAdjustmentStartLocation, CarryAdjustmentGoalLocation, Alpha);
		if (!IsCarryObjectPathClear(GetCarryGuideLocation(), Next))
		{
			Fail(TEXT("Carry height adjustment was obstructed"));
			return;
		}
		SetCarryGuideLocation(Next);
		if (Alpha >= 1.0f - KINDA_SMALL_NUMBER)
		{
			if (CarrySpec.bPickupAnimationContainsLift)
			{
				InteractionAnimInstance->SetPlaying(false);
			}
			{
				// The first adjustment lifts at the pickup XY. Bring the raised box
				// to its hand anchor before walking; this does not decide the route.
				const FVector Anchor = GetCarryAnchorLocation();
				if (FVector::Dist(GetCarryGuideLocation(), Anchor) > 1.0f)
				{
					if (!IsCarryObjectPathClear(GetCarryGuideLocation(), Anchor))
					{
						BeginCarryTravel();
						return;
					}
					CarryAdjustmentStartLocation = GetCarryGuideLocation();
					CarryAdjustmentGoalLocation = Anchor;
					CarryPhaseElapsedSeconds = 0.0f;
					Status.Phase = TEXT("adjust_pickup");
				}
				else
				{
					BeginCarryTravel();
					if (bCarryPostRoutePoseSettle
						&& CarryPhase == ECarryPhase::Travel)
						bCarryTravelPendingAnimationReset = true;
					bCarryPostRoutePoseSettle = false;
				}
			}
		}
	}
	else if (CarryPhase == ECarryPhase::Hold)
	{
		Status.CarryPostureAlpha = CarryReachPostureAlpha
			* (1.0f - CarryTravelWalkBlendAlpha);
		SetCarryGuideLocation(GetCarryTravelAnchorLocation());
	}
	else if (CarryPhase == ECarryPhase::Travel)
	{
		TickCarryGlobalTravel(DeltaTime);
		if (!bCarryInteraction || !IsValid(Target)) return;
	}
	else if (CarryPhase == ECarryPhase::SettleFeet)
	{
		// Preserve the arrival grip. Body and held prop share a single turn;
		// placement requests a position, not a new absolute object yaw.
		FRotator Rotation = Owner->GetActorRotation();
		const float PlacementYaw = CarryTaskForward.Rotation().Yaw;
		const float TurnDelta = FMath::FindDeltaAngleDegrees(CarryPlacementStartActorYaw, PlacementYaw);
		const float SettleDuration = FMath::Max3(CarryTransitionDurationSeconds, 0.25f,
			2.0f * FMath::Abs(TurnDelta) / 180.0f);
		const float StageAlpha = FMath::InterpEaseInOut(0.0f, 1.0f,
			FMath::Clamp(CarryPhaseElapsedSeconds / SettleDuration, 0.0f, 1.0f), 2.0f);
		Rotation.Yaw = CarryPlacementStartActorYaw + TurnDelta * StageAlpha;
		// Rotate the held object around the planted character while the character
		// turns toward the final placement axis. This is the proven traditional
		// carry hand-off: object and torso share one arc, so searched placement
		// cannot leave the box at the character's side and pull an arm through it.
		const FVector ActorNow = Owner->GetActorLocation();
		const FVector StartOffset =
			CarryLowerStartTransform.GetLocation() - ActorNow;
		const FVector GoalOffset = CarryPlacementSettleTargetLocation - ActorNow;
		const float StartYaw = StartOffset.Rotation().Yaw;
		const float GoalYaw = GoalOffset.Rotation().Yaw;
		const float ArcYaw = StartYaw
			+ FMath::FindDeltaAngleDegrees(StartYaw, GoalYaw) * StageAlpha;
		const float ArcRadius = FMath::Lerp(
			StartOffset.Size2D(), GoalOffset.Size2D(), StageAlpha);
		FVector StagedObject = ActorNow + FRotator(0.0f, ArcYaw, 0.0f)
			.Vector() * ArcRadius;
		StagedObject.Z = FMath::Lerp(
			CarryLowerStartTransform.GetLocation().Z,
			CarryPlacementSettleTargetLocation.Z, StageAlpha);
		if (!IsCarryObjectPathClear(GetCarryGuideLocation(), StagedObject))
		{
			Fail(TEXT("Carry object placement staging became blocked"));
			return;
		}
		const FQuat TurnRotation = FRotator(0.0f, TurnDelta * StageAlpha, 0.0f).Quaternion();
		const FQuat StagedRotation = (TurnRotation * CarryLowerStartTransform.GetRotation()).GetNormalized();
		FTransform StagedTransform = GetCarryGuideTransform();
		StagedTransform.SetLocation(StagedObject);
		StagedTransform.SetRotation(StagedRotation);
		if (!IsCarryObjectTurnClear(GetCarryGuideTransform(), StagedTransform))
		{
			Fail(TEXT("Carry placement turn has insufficient object clearance"));
			return;
		}
		Owner->SetActorRotation(Rotation);
		SetCarryGuideLocation(StagedObject);
		SetCarryGuideRotation(StagedRotation.Rotator());
		Status.CarryPostureAlpha = 0.0f;
		if (CarryPhaseElapsedSeconds >= SettleDuration
			&& FMath::Abs(FMath::FindDeltaAngleDegrees(
				Rotation.Yaw, PlacementYaw)) <= 2.0f)
		{
			CarryLowerStartTransform = GetCarryGuideTransform();
			if (!CarrySpec.bPickupAnimationContainsLift && !CarryPlaceSequence)
			{
				// Measure the final two-hand reach from the planted idle pose.
				// Lower the pelvis with anchored feet before borrowing the old
				// pickup clip's forward bend. A nearly stationary final placement
				// never needs that pickup bend.
				FTransform FinalGripTransform = GetCarryGuideTransform();
				FinalGripTransform.SetLocation(CarryDropLocation);
				// Lower without spinning the box relative to the acquired grip.
				const FTransform CurrentGripTransform = GetCarryGuideTransform();
				const FVector LeftLocalGrip = bCarryGripLocalAnchorsValid
					? CarryLeftGripLocalPoint
					: CurrentGripTransform.InverseTransformPosition(
						Status.LeftHandTargetWorld);
				const FVector RightLocalGrip = bCarryGripLocalAnchorsValid
					? CarryRightGripLocalPoint
					: CurrentGripTransform.InverseTransformPosition(
						Status.RightHandTargetWorld);
				const auto RequiredShoulderDrop = [&](const FName ShoulderName,
					const FName ElbowName, const FName WristName,
					const FVector FinalGrip)
				{
					const FVector Shoulder = Mesh->GetBoneLocation(
						ShoulderName, EBoneSpaces::WorldSpace);
					const FVector Elbow = Mesh->GetBoneLocation(
						ElbowName, EBoneSpaces::WorldSpace);
					const FVector Wrist = Mesh->GetBoneLocation(
						WristName, EBoneSpaces::WorldSpace);
					const float ArmLength = FVector::Distance(Shoulder, Elbow)
						+ FVector::Distance(Elbow, Wrist);
					const float Reach = FMath::Max(1.0f,
						ArmLength * FMath::Min(CarrySpec.MaxReachScale, 1.02f)
						- 2.0f);
					const float Horizontal = FVector::Dist2D(Shoulder, FinalGrip);
					const float VerticalReach = FMath::Sqrt(FMath::Max(
						0.0f, FMath::Square(Reach) - FMath::Square(Horizontal)));
					return FMath::Max(0.0f, Shoulder.Z - FinalGrip.Z
						- VerticalReach);
				};
				const float RequiredDrop = FMath::Max(
					RequiredShoulderDrop(LeftShoulder, LeftElbow, LeftWrist,
						FinalGripTransform.TransformPosition(LeftLocalGrip)),
					RequiredShoulderDrop(RightShoulder, RightElbow, RightWrist,
						FinalGripTransform.TransformPosition(RightLocalGrip)));
				const float ExistingLowering = CarryPlacementBodyLoweringCm
					* CarryPlacementBodyLoweringAlpha;
				const FBox BoxBounds = Target->GetComponentsBoundingBox(true);
				const float FinalBoxTopZ = CarryDropLocation.Z
					+ (BoxBounds.IsValid ? BoxBounds.GetExtent().Z : 0.0f);
				const float HeadZ = Mesh->GetBoneLocation(
					TEXT("head"), EBoneSpaces::WorldSpace).Z;
				const float HeadDropBudget = FMath::Max(0.0f,
					HeadZ - FinalBoxTopZ - 18.0f);
				const float AddedLegLowering = FMath::Min3(
					RequiredDrop, FMath::Max(0.0f, 45.0f - ExistingLowering),
					HeadDropBudget);
				CarryPlacementBodyLoweringTargetCm = ExistingLowering
					+ AddedLegLowering;
				const float FinalObjectDropCm = FMath::Max(0.0f,
					CarryLowerStartTransform.GetLocation().Z - CarryDropLocation.Z);
				const float DownwardIntent = FMath::SmoothStep(
					6.0f, 35.0f, FinalObjectDropCm);
				CarryPlacementPostureTargetAlpha = FMath::Min3(
					CarryPlacementPostureTargetAlpha * DownwardIntent,
					FMath::Max(0.0f, RequiredDrop - AddedLegLowering) / 45.0f,
					// The traditional pickup pose can move the head more than the
					// shoulders. Reserve 65 cm of head travel per full blend.
					FMath::Max(0.0f, HeadDropBudget - AddedLegLowering) / 65.0f);
				bCarryPlacementUsesPickupPose =
					CarryPlacementPostureTargetAlpha > 0.01f;
				UE_LOG(LogTemp, Display,
					TEXT("[SimInteraction] legacy carry placement: final_drop=%.1f reach_drop=%.1f leg_lower=%.1f bend_alpha=%.3f head_budget=%.1f"),
					FinalObjectDropCm, RequiredDrop,
					CarryPlacementBodyLoweringTargetCm,
					CarryPlacementPostureTargetAlpha, HeadDropBudget);
			}
			CarryPhase = ECarryPhase::Lower;
			CarryPhaseElapsedSeconds = 0.0f;
			Status.Phase = bCarryElevatedPlacement
				? TEXT("place") : TEXT("lower");
			if (bCarryPlacementUsesPickupPose)
			{
				FPoseSnapshot PlacementSourcePose;
				Mesh->SnapshotPose(PlacementSourcePose);
				InteractionAnimInstance->RequestManualPoseBlendFromSnapshot(
					PlacementSourcePose, 0.0f, true);
			}
			// Let the proxy cache the planted pose before loading the crouch or
			// authored placement clip on the following component tick.
			bCarryLowerPosePending = true;
		}
	}
	else if (CarryPhase == ECarryPhase::Lower)
	{
		if (bCarryLowerPosePending)
		{
			if ((CarrySpec.bPickupAnimationContainsLift || CarryPlaceSequence)
				&& InteractionAnimInstance)
			{
				if (!bCarryPlaceBlendArmed)
				{
					RequestCarryPoseBlend(CarryTransitionDurationSeconds);
				}
			}
			const bool bKeepIdlePose = !CarrySpec.bPickupAnimationContainsLift
				&& !CarryPlaceSequence && !bCarryPlacementUsesPickupPose;
			const FString& PlacementAsset = CarryPlaceSequence
				? CarrySpec.PlaceAnimationAsset : CarrySpec.PickupAnimationAsset;
			if ((!bKeepIdlePose && !LoadCarryAnimation(PlacementAsset, false))
				|| !InteractionAnimInstance)
			{
				Fail(TEXT("Carry placement pose became unavailable"));
				return;
			}
			if (bKeepIdlePose)
			{
				InteractionAnimInstance->SetPlaying(false);
			}
			else if (CarryPlaceSequence)
			{
				InteractionAnimInstance->SetPosition(0.0f, false);
				InteractionAnimInstance->SetPlayRate(
					CarryPlaceSequence->GetPlayLength()
					/ CarrySpec.LowerDurationSeconds);
				InteractionAnimInstance->SetReverse(false);
				InteractionAnimInstance->SetPlaying(true);
			}
			else
			{
				InteractionAnimInstance->SetPosition(
					CarryPickupSequence->GetPlayLength(), false);
				if (CarrySpec.bPickupAnimationContainsLift)
				{
					InteractionAnimInstance->SetPlayRate(
						CarryPickupSequence->GetPlayLength()
						/ CarrySpec.LowerDurationSeconds);
					InteractionAnimInstance->SetReverse(true);
					InteractionAnimInstance->SetPlaying(true);
				}
				else
				{
					InteractionAnimInstance->SetPlaying(false);
				}
			}
			CarryPhaseElapsedSeconds = 0.0f;
			bCarryLowerPosePending = false;
		}
		const float LinearAlpha = FMath::Clamp(
			CarryPhaseElapsedSeconds / CarrySpec.LowerDurationSeconds, 0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, LinearAlpha, 2.0f);
		// Ground placement reuses the pickup crouch in reverse. An elevated
		// target instead keeps the carry torso upright and lets two-hand IK
		// extend both arms to the requested support height.
		CarryPlacementProgressAlpha = Alpha;
		const float PlacementPostureAlpha =
			CarryPlacementPostureTargetAlpha * Alpha;
		if (bCarryPlacementUsesPickupPose)
		{
			InteractionAnimInstance->SetManualPoseBlendAlpha(PlacementPostureAlpha);
		}
		Status.CarryPostureAlpha = (CarrySpec.bPickupAnimationContainsLift || CarryPlaceSequence)
			? 0.0f : PlacementPostureAlpha;
		// Move the object centre continuously to the requested centre. Hand
		// targets are recomputed from the object's bottom face below, so the
		// wrists follow the same trajectory through IK. Following a stale
		// wrist-to-object offset here and snapping on the final frame caused the
		// visible upward jump at release.
		const FVector LowerObjectLocation = FMath::Lerp(
			CarryLowerStartTransform.GetLocation(), CarryDropLocation, Alpha);
		SetCarryGuideLocation(LowerObjectLocation);
		const bool bGuideAtDestination = Alpha >= 1.0f - KINDA_SMALL_NUMBER;
		const float PhysicalPlacementErrorCm = IsPhysicalCarry()
			? FVector::Distance(Target->GetActorLocation(), CarryDropLocation) : 0.0f;
		UPrimitiveComponent* PhysicalBody = IsPhysicalCarry() && IsValid(Target)
			? Cast<UPrimitiveComponent>(Target->GetRootComponent()) : nullptr;
		const float PhysicalLinearSpeedCmPerSecond = PhysicalBody
			? PhysicalBody->GetPhysicsLinearVelocity().Size() : 0.0f;
		const float PhysicalAngularSpeedRadPerSecond = PhysicalBody
			? PhysicalBody->GetPhysicsAngularVelocityInRadians().Size() : 0.0f;
		// Releasing as soon as a fast-moving body merely crosses the destination
		// lets it retain a large downward impulse and miss a narrow support. Wait
		// until the dynamic body is both centred and settled before opening the
		// wrist constraints.
		const bool bPhysicalBodyReady = !IsPhysicalCarry()
			|| (PhysicalPlacementErrorCm <= 10.0f
				&& PhysicalLinearSpeedCmPerSecond <= 20.0f
				&& PhysicalAngularSpeedRadPerSecond <= 1.5f);
		if (bGuideAtDestination && bPhysicalBodyReady)
		{
			// Animation detaches immediately. Physical carry releases only the
			// wrist joints here, leaving the target dynamic during the hand fade so
			// gravity and support collision determine its final resting transform.
			if (IsPhysicalCarry())
			{
				ReleasePhysicalContact();
				UpdateTargetRuntimeStatus();
			}
			else
			{
				RestoreInteractionMode();
			}
			CarryPhase = ECarryPhase::Release;
			CarryPhaseElapsedSeconds = 0.0f;
			bCarryReleaseZeroPosePresented = false;
			Status.Phase = TEXT("release");
			Status.HumanoidSpeedCmPerSecond = 0.0f;
			Status.TargetSpeedCmPerSecond = 0.0f;
		}
		else if (bGuideAtDestination && IsPhysicalCarry())
		{
			Status.Phase = TEXT("physical_place_settle");
		}
	}

	float PickupLowering = 0.0f;
	if (CarryPhase == ECarryPhase::Reach)
	{
		PickupLowering = CarrySpec.PickupBodyLoweringCm
			* CarryReachPostureAlpha;
	}
	else if (CarryPhase == ECarryPhase::Lift
		|| CarryPhase == ECarryPhase::AdjustPickup)
	{
		const float Rise = GetCarryGuideLocation().Z
			- CarryInitialTargetTransform.GetLocation().Z;
		const float TotalRise = FMath::Max(GetCarryAnchorLocation().Z
			- CarryInitialTargetTransform.GetLocation().Z, 1.0f);
		const float RiseAlpha = FMath::Clamp(Rise / TotalRise, 0.0f, 1.0f);
		float RemainingLoweringAlpha = 1.0f - RiseAlpha;
		if (IsPhysicalCarry()
			&& CarrySpec.HoldDirection == ECarryHoldDirection::Side)
		{
			// A low side grip can request substantial pelvis lowering. Keeping that
			// lowering linear with the box rise leaves the torso folded forward after
			// the load has already cleared the ground, placing the head through the
			// near face of the box. Let the body recover earlier while the existing
			// hand IK maintains side contact throughout the lift.
			RemainingLoweringAlpha = FMath::Pow(RemainingLoweringAlpha, 2.5f);
		}
		PickupLowering = CarrySpec.PickupBodyLoweringCm
			* RemainingLoweringAlpha;
        // Continue from the resolved reach posture: switching phases must not
        // suddenly request the full configured crouch after a partial reach.
        if (!IsPhysicalCarry() && CarrySpec.HoldDirection == ECarryHoldDirection::Bottom)
            PickupLowering *= CarryReachPostureAlpha;
		if (IsPhysicalCarry()
			&& CarrySpec.HoldDirection == ECarryHoldDirection::Side)
		{
			const auto SmoothStep = [](const float Start, const float End,
				const float Value)
			{
				const float Alpha = FMath::Clamp((Value - Start)
					/ FMath::Max(End - Start, KINDA_SMALL_NUMBER), 0.0f, 1.0f);
				return Alpha * Alpha * (3.0f - 2.0f * Alpha);
			};
			const float ClearanceLiftAlpha = SmoothStep(0.30f, 0.55f, RiseAlpha)
				* (1.0f - SmoothStep(0.82f, 1.0f, RiseAlpha));
			// Raise the torso by up to 6 cm through the middle of the lift, then
			// smoothly return to the authored carry pose before the phase boundary.
			// ApplyGroundedBodyLowering restores the source ankle positions after
			// this pelvis offset, and the carry hand IK preserves the grip points.
			PickupLowering -= 6.0f * ClearanceLiftAlpha;
		}
	}
	if (CarryPhase == ECarryPhase::Travel)
	{
		PickupLowering = CarryPlacementBodyLoweringCm
			* CarryPlacementBodyLoweringAlpha;
	}
	else if (CarryPhase == ECarryPhase::SettleFeet)
	{
		// The blend source already includes travel's leg lowering. Fade the
		// procedural copy in as that source fades out, rather than applying it
		// twice on the first stopped frame.
		const float SettleAlpha = FMath::InterpEaseInOut(
			0.0f, 1.0f,
			FMath::Clamp(CarryPhaseElapsedSeconds
				/ FMath::Max(CarryTransitionDurationSeconds, 0.25f),
				0.0f, 1.0f), 2.0f);
		PickupLowering = CarryPlacementBodyLoweringCm
			* CarryPlacementBodyLoweringAlpha * SettleAlpha;
	}
	else if (CarryPhase == ECarryPhase::Lower)
	{
		if (!CarrySpec.bPickupAnimationContainsLift && !CarryPlaceSequence)
		{
			PickupLowering = bCarryPlacementUsesPickupPose
				? CarryPlacementBodyLoweringTargetCm * CarryPlacementProgressAlpha
				: FMath::Lerp(CarryPlacementBodyLoweringCm
						* CarryPlacementBodyLoweringAlpha,
						CarryPlacementBodyLoweringTargetCm,
						CarryPlacementProgressAlpha);
		}
		else
		{
			PickupLowering = CarryPlacementBodyLoweringCm
				* CarryPlacementBodyLoweringAlpha
				* (1.0f - CarryPlacementProgressAlpha);
		}
	}
	else if (CarryPhase == ECarryPhase::Release
		&& !CarrySpec.bPickupAnimationContainsLift && !CarryPlaceSequence)
	{
		const float ReleaseAlpha = FMath::InterpEaseInOut(
			0.0f, 1.0f,
			FMath::Clamp(CarryPhaseElapsedSeconds
				/ CarrySpec.ReleaseDurationSeconds, 0.0f, 1.0f), 2.0f);
		PickupLowering = CarryPlacementBodyLoweringTargetCm
			* (1.0f - ReleaseAlpha);
		if (bCarryPlacementUsesPickupPose)
		{
			InteractionAnimInstance->SetManualPoseBlendAlpha(
				CarryPlacementPostureTargetAlpha * (1.0f - ReleaseAlpha));
		}
	}
	// Once the authored travel gait is installed, it owns the pelvis and legs.
	// Contact fitting acts on the prop and arms without re-solving the stance.
	const bool bTravelPhase = CarryPhase == ECarryPhase::Travel;
	const bool bAuthoredTravelGait = bTravelPhase && CarryWalkSequence
		&& !bCarryTravelAnimationSwitchPending;
	if (bAuthoredTravelGait)
	{
		PickupLowering = 0.0f;
	}
	InteractionAnimInstance->SetBodyLoweringCm(PickupLowering);
	InteractionAnimInstance->SetAdaptiveCarryBody(!bAuthoredTravelGait);
	InteractionAnimInstance->SetPickupBodyAdaptation(
		!bAuthoredTravelGait && !IsPhysicalCarry()
		&& (CarrySpec.HoldDirection == ECarryHoldDirection::Bottom
			|| CarrySpec.HoldDirection == ECarryHoldDirection::Side)
        && (CarryPhase == ECarryPhase::Reach || CarryPhase == ECarryPhase::Lift
            || CarryPhase == ECarryPhase::AdjustPickup));
	// Ground alignment translates the skeletal mesh. Apply it before converting
	// world-space grip points into mesh space, otherwise the IK target is moved
	// away from the prop after it has already been calculated.
	UpdateCarryGroundAlignment(DeltaTime, false);
	if (bTravelPhase && Status.bTargetAttached && bCarryGripLocalAnchorsValid
		&& !LeftShoulder.IsNone() && !RightShoulder.IsNone()
		&& !LeftElbow.IsNone() && !RightElbow.IsNone()
		&& !LeftWrist.IsNone() && !RightWrist.IsNone())
	{
		// BeginCarryTravel deliberately keeps the accepted lift pose for one more
		// evaluation before loading the walk clip.  The prop still needs the same
		// wrist fit on that transition frame; skipping it leaves the newly selected
		// travel anchor outside both rigid arm chains for one rendered frame.
		// The component commands the prop one frame before the newly advanced
		// walk pose is visible. At clip entry and loop seams that pose can move a
		// shoulder farther than a rigid two-link arm can follow. Treat each local
		// grip as a sphere constraint on the prop origin and alternately project
		// the guide into the intersection. This moves the load, never stretches a
		// bone, and leaves one centimetre of reach reserve for evaluation latency.
		const FName SolveShoulders[2] = {LeftShoulder, RightShoulder};
		const FName SolveElbows[2] = {LeftElbow, RightElbow};
		const FName SolveWrists[2] = {LeftWrist, RightWrist};
		const FVector GripLocal[2] = {
			CarryLeftGripLocalPoint, CarryRightGripLocalPoint};
		FTransform Guide = GetCarryGuideTransform();
		// Once attached, the fixed local grips define the rigid prop transform.
		// Bottom carry retains its absolute two-wrist fit. Side carry deliberately
		// keeps the authored forward anchor so the wider volume clears the torso;
		// the reach-sphere projection below still pulls it back whenever either
		// rigid arm cannot reach, without stretching bones.
		const FVector FittedOrigin = 0.5f * (
			Mesh->GetBoneLocation(SolveWrists[0], EBoneSpaces::WorldSpace)
				- Guide.TransformVector(GripLocal[0])
			+ Mesh->GetBoneLocation(SolveWrists[1], EBoneSpaces::WorldSpace)
				- Guide.TransformVector(GripLocal[1]));
		if (CarrySpec.HoldDirection != ECarryHoldDirection::Side
			&& FVector::Distance(Guide.GetLocation(), FittedOrigin) > 0.01f
			&& IsCarryObjectPathClear(Guide.GetLocation(), FittedOrigin))
		{
			SetCarryGuideLocation(FittedOrigin);
			Guide = GetCarryGuideTransform();
		}
		FVector ProjectedOrigin = Guide.GetLocation();
		bool bCanProject = true;
		float ReachRadius[2] = {0.0f, 0.0f};
		FVector OriginSphereCenter[2];
		for (int32 Hand = 0; Hand < 2; ++Hand)
		{
			if (Mesh->GetBoneIndex(SolveShoulders[Hand]) == INDEX_NONE
				|| Mesh->GetBoneIndex(SolveElbows[Hand]) == INDEX_NONE
				|| Mesh->GetBoneIndex(SolveWrists[Hand]) == INDEX_NONE)
			{
				bCanProject = false;
				break;
			}
			const FVector Shoulder = Mesh->GetBoneLocation(
				SolveShoulders[Hand], EBoneSpaces::WorldSpace);
			const FVector Elbow = Mesh->GetBoneLocation(
				SolveElbows[Hand], EBoneSpaces::WorldSpace);
			const FVector Wrist = Mesh->GetBoneLocation(
				SolveWrists[Hand], EBoneSpaces::WorldSpace);
			const float Upper = FVector::Distance(Shoulder, Elbow);
			const float Forearm = FVector::Distance(Elbow, Wrist);
			const float MaxInteriorRadians = FMath::DegreesToRadians(165.0f);
				const float MaxBentReach = FMath::Sqrt(FMath::Max(0.0f,
					FMath::Square(Upper) + FMath::Square(Forearm)
					- 2.0f * Upper * Forearm * FMath::Cos(MaxInteriorRadians)));
				// Shoulder positions are sampled from the preceding evaluated pose. During
				// the lift-to-walk blend they can move several centimetres before this
				// component sees them again, so temporarily keep the prop deeper inside
				// both reach balls. Fade to the normal one-centimetre gait reserve.
				const float EntryLinearAlpha = CarryTransitionDurationSeconds > KINDA_SMALL_NUMBER
					? FMath::Clamp(CarryPhaseElapsedSeconds
						/ CarryTransitionDurationSeconds, 0.0f, 1.0f)
					: 1.0f;
				const float ReachReserveCm = FMath::Lerp(7.0f, 1.0f,
					FMath::SmoothStep(0.0f, 1.0f, EntryLinearAlpha));
				ReachRadius[Hand] = FMath::Max(1.0f,
					MaxBentReach - ReachReserveCm);
			OriginSphereCenter[Hand] = Shoulder
				- Guide.TransformVector(GripLocal[Hand]);
		}
		if (bCanProject)
		{
			// Alternating projection converges to the closest point in the
			// intersection of these two convex reach balls when it is non-empty.
			for (int32 Iteration = 0; Iteration < 8; ++Iteration)
			{
				for (int32 Hand = 0; Hand < 2; ++Hand)
				{
					const FVector FromCenter =
						ProjectedOrigin - OriginSphereCenter[Hand];
					const float Distance = FromCenter.Size();
					if (Distance > ReachRadius[Hand] && Distance > KINDA_SMALL_NUMBER)
					{
						ProjectedOrigin = OriginSphereCenter[Hand]
							+ FromCenter * (ReachRadius[Hand] / Distance);
					}
				}
			}
				const float ProjectionDelta = FVector::Distance(
					Guide.GetLocation(), ProjectedOrigin);
				const bool bProjectionPathClear = ProjectionDelta <= 0.01f
					|| IsCarryObjectPathClear(Guide.GetLocation(), ProjectedOrigin);
				if (ProjectionDelta > 0.01f && bProjectionPathClear)
			{
				SetCarryGuideLocation(ProjectedOrigin);
			}
		}
	}
	FVector LeftTarget;
	FVector RightTarget;
	FVector LeftPalm;
	FVector RightPalm;
	FVector FingerForward;
	FVector RightFingerForward;
	if (!ComputeCarryHandTargets(
		LeftTarget, RightTarget, LeftPalm, RightPalm, FingerForward, RightFingerForward))
	{
		Fail(TEXT("Could not compute both carry grip targets"));
		return;
	}
	// The object trajectory drives a fixed grasp; arm/body IK follows it.
	// Pulling the object back toward last frame's evaluated wrists creates a
	// persistent lag during settling and a position jump when lowering begins.
	if (Status.bTargetAttached && CarryPhase != ECarryPhase::Release)
	{
		const float Error = FMath::Max(Status.LeftHandErrorCm, Status.RightHandErrorCm);
		const float ContactLossThresholdCm = 8.0f;
		CarryContactLossSeconds = Error > ContactLossThresholdCm
			? CarryContactLossSeconds + DeltaTime : 0.0f;
		if (CarryContactLossSeconds > 0.5f)
		{
			Fail(FString::Printf(TEXT("Carry contact lost during %s (max=%.1f cm left=%.1f cm right=%.1f cm); posture limit reached"),
				*Status.Phase, Error, Status.LeftHandErrorCm,
				Status.RightHandErrorCm));
			return;
		}
	}
	float IKAlpha = CarrySpec.CarryIKAlpha;
	const FTransform CarryComponentTransform = Mesh->GetComponentTransform();
	const FVector ResidualLeftTargetWorld =
		CarryComponentTransform.TransformPosition(LeftTarget);
	const FVector ResidualRightTargetWorld =
		CarryComponentTransform.TransformPosition(RightTarget);
	const float MeanAuthoredWristErrorCm = 0.5f * (
		FVector::Distance(Mesh->GetBoneLocation(LeftWrist, EBoneSpaces::WorldSpace),
			ResidualLeftTargetWorld)
		+ FVector::Distance(Mesh->GetBoneLocation(RightWrist, EBoneSpaces::WorldSpace),
			ResidualRightTargetWorld));
	const float ResidualLinearAlpha = FMath::Clamp(
		(MeanAuthoredWristErrorCm - 1.5f)
			/ FMath::Max(CarrySpec.LiftIKFullErrorCm - 1.5f, KINDA_SMALL_NUMBER),
		0.0f, 1.0f);
	const float ResidualIKAlpha = FMath::Lerp(
		CarrySpec.MinLiftIKAlpha, CarrySpec.CarryIKAlpha,
		FMath::SmoothStep(0.0f, 1.0f, ResidualLinearAlpha));
	if (CarryPhase == ECarryPhase::Reach)
	{
		if (bEntryTransitionActive)
		{
			IKAlpha = 0.0f;
			Status.CarryPostureAlpha = 0.0f;
			Status.bCarryPostureHeightResolved = false;
		}
		else
		{
		++CarryReachPoseEvaluationFrames;
		// Drive the reach IK from the first crouch frame.  The torso and hands
		// therefore move toward the object together instead of performing a
		// crouch first and a separate arm reach afterwards.
		CarryReachContactElapsedSeconds = FMath::Min(
			CarrySpec.ReachDurationSeconds,
			CarryReachContactElapsedSeconds + DeltaTime);
		// Pickup contact may require full IK to acquire the object. Once attached,
		// carry drops to CarryIKAlpha and lets the authored arm pose lead.
		const float ReachLinearAlpha = FMath::Clamp(
			CarryReachContactElapsedSeconds / CarrySpec.ReachDurationSeconds,
			0.0f, 1.0f);
		// Side grips must reach the two opposing faces before attachment. The
		// residual-error heuristic can settle near its minimum while the wrists
		// remain several centimetres from those faces, then full lift IK snaps
		// both arms on the first attached frame. Finish the reach at carry IK.
		const float ReachTargetIKAlpha = CarrySpec.CarryIKAlpha;
		IKAlpha = FMath::InterpEaseInOut(
			0.0f, ReachTargetIKAlpha, ReachLinearAlpha, 2.0f);
		const FTransform ComponentTransform = Mesh->GetComponentTransform();
		const FVector LeftTargetWorld = ComponentTransform.TransformPosition(LeftTarget);
		const FVector RightTargetWorld = ComponentTransform.TransformPosition(RightTarget);
		const FVector LeftWristWorld = Mesh->GetBoneLocation(
			LeftWrist, EBoneSpaces::WorldSpace);
		const FVector RightWristWorld = Mesh->GetBoneLocation(
			RightWrist, EBoneSpaces::WorldSpace);
		const FVector LeftShoulderWorld = Mesh->GetBoneLocation(
			LeftShoulder, EBoneSpaces::WorldSpace);
		const FVector RightShoulderWorld = Mesh->GetBoneLocation(
			RightShoulder, EBoneSpaces::WorldSpace);
		const float WristHeight = 0.5f * (LeftWristWorld.Z + RightWristWorld.Z);
		const float TargetBottom = 0.5f * (LeftTargetWorld.Z + RightTargetWorld.Z);
		Status.CarryWristHeightCm = WristHeight;
		Status.CarryTargetBottomZCm = TargetBottom;
		const bool bHandsLowEnough = WristHeight <= TargetBottom + 1.0f;
		const bool bFixedBendCanReach =
			FVector::Distance(LeftShoulderWorld, LeftTargetWorld)
				<= CarryReferenceLeftArmSpanCm + 1.0f
			&& FVector::Distance(RightShoulderWorld, RightTargetWorld)
				<= CarryReferenceRightArmSpanCm + 1.0f;
		if (!bCarryReachHeightResolved)
		{
			// The first reach tick still exposes the pose from before the pickup
			// sequence/manual blend was evaluated. It can appear low enough and
			// incorrectly freeze an upright side carry at alpha zero. Require one
			// complete skeletal evaluation before accepting the matched height.
			const bool bPickupPoseEvaluated = CarryReachPoseEvaluationFrames >= 2;
			const bool bPostureMatchesGrip = bHandsLowEnough || bFixedBendCanReach;
			if (bPickupPoseEvaluated && (bPostureMatchesGrip
				|| CarryReachPostureAlpha >= 1.0f - KINDA_SMALL_NUMBER)
				)
			{
				bCarryReachHeightResolved = true;
			}
			else
			{
				CarryReachPostureAlpha = FMath::Min(
					1.0f, CarryReachPostureAlpha
						+ DeltaTime / CarrySpec.ReachDurationSeconds);
				InteractionAnimInstance->SetManualPoseBlendAlpha(
					CarryReachPostureAlpha);
			}
		}
		Status.CarryPostureAlpha = CarryReachPostureAlpha;
		Status.bCarryPostureHeightResolved = bCarryReachHeightResolved;
		}
	}
	else if (CarryPhase == ECarryPhase::Lift
		|| CarryPhase == ECarryPhase::AdjustPickup)
	{
		// Keep both wrists attached while the box moves. Measuring residual error
		// from last frame's IK-corrected pose makes alpha alternate between its
		// minimum and maximum as the authored clip moves the hands away.
		IKAlpha = CarrySpec.CarryIKAlpha;
	}
	else if (CarryPhase == ECarryPhase::Lower)
	{
		// Placement is a task-space constraint. Full IK keeps both hands on the
		// object's moving bottom plane; the source clip still drives the torso and
		// elbow bending plane. Release fades the constraint after placement.
		IKAlpha = CarrySpec.CarryIKAlpha;
	}
	else if (CarryPhase == ECarryPhase::Release)
	{
		const float LinearAlpha = FMath::Clamp(
			CarryPhaseElapsedSeconds / CarrySpec.ReleaseDurationSeconds, 0.0f, 1.0f);
		const float ReleaseAlpha = FMath::InterpEaseInOut(
			0.0f, 1.0f, LinearAlpha, 2.0f);
		IKAlpha = CarrySpec.CarryIKAlpha * (1.0f - ReleaseAlpha);
		Status.CarryPostureAlpha = CarryPlacementPostureTargetAlpha;
	}
	// Keep full two-hand IK active during G1 travel. The adaptive body solver is
	// disabled separately for this phase, so wrist pinning does not reintroduce
	// the crouched travel posture while both palms remain on their captured grips.
	const float ResidualPalmAlignmentAlpha = CarrySpec.PalmAlignmentAlpha
		* FMath::Clamp(IKAlpha / FMath::Max(CarrySpec.CarryIKAlpha,
			KINDA_SMALL_NUMBER), 0.0f, 1.0f);
	InteractionAnimInstance->SetInteractionTargets(
		LeftTarget, RightTarget, LeftPalm, RightPalm, FingerForward,
		LeftFingerAxisInWrist, RightFingerAxisInWrist,
		LeftPalmAxisInWrist, RightPalmAxisInWrist,
		IKAlpha, ResidualPalmAlignmentAlpha, CarrySpec.MaxReachScale, true,
		0.0f, 0.0f, CarrySpec.HoldDirection == ECarryHoldDirection::Side,
		(CarryPhase == ECarryPhase::Reach
			&& !bEntryTransitionActive
			&& IKAlpha >= CarrySpec.CarryIKAlpha - KINDA_SMALL_NUMBER)
		|| CarryPhase == ECarryPhase::Lift
			|| CarryPhase == ECarryPhase::AdjustPickup
		|| CarryPhase == ECarryPhase::Hold
		|| CarryPhase == ECarryPhase::Travel
			|| CarryPhase == ECarryPhase::SettleFeet
			|| CarryPhase == ECarryPhase::Lower,
		!CarrySpec.bPickupAnimationContainsLift && !CarryPlaceSequence
			&& (CarryPhase == ECarryPhase::Travel
				|| CarryPhase == ECarryPhase::SettleFeet
				|| CarryPhase == ECarryPhase::Lower));
	InteractionAnimInstance->SetCarryFingerDirections(FingerForward, RightFingerForward);
	const FTransform ContactMeshTransform = Mesh->GetComponentTransform();
    FTransform PickupBoundsFrame = Target->GetActorTransform();
    PickupBoundsFrame.SetLocation(PickupBoundsFrame.TransformPosition(CarryObjectLocalBoundsCenter));
    InteractionAnimInstance->SetPickupObstacleBounds(
        PickupBoundsFrame.GetRelativeTransform(ContactMeshTransform), CarryObjectLocalBoundsExtent);
	InteractionAnimInstance->SetBottomCarrySurfaces(
		!IsPhysicalCarry()
			&& (CarrySpec.HoldDirection == ECarryHoldDirection::Bottom
				|| CarrySpec.HoldDirection == ECarryHoldDirection::Side),
		Status.bTargetAttached,
		ContactMeshTransform.InverseTransformPosition(Status.LeftPalmContactWorld),
		ContactMeshTransform.InverseTransformPosition(Status.RightPalmContactWorld),
		CarryPhase == ECarryPhase::Reach && !bEntryTransitionActive,
		CarryPhase == ECarryPhase::Release);
	// Read the last pose evaluated by the normal skeletal-mesh tick. Forcing a
	// second RefreshBoneTransforms here is unsafe after a phase changes its
	// single-node asset/manual-blend state: it can re-enter the native anim proxy
	// while this component is still updating it. A one-frame sampled-pose delay
	// is deterministic at fixed timestep and is hidden by the interpolated object
	// motion and vertical alignment below.
	// Object height is task-authored by CarryHeightCm. The animation continues
	// to drive the torso, shoulders, and elbow character, while arm IK places
	// both wrists on the object's current contact plane. Letting the object follow
	// the authored wrists here made carry_height ineffective and allowed the two
	// hands to settle at different heights.
	// Keep carry orientation telemetry live as well as the target-position
	// errors. This validates that side carry clamps the object with opposing
	// palms instead of merely placing both wrists near the side planes.
	const FVector DesiredLeftPalmWorld = CarrySpec.HoldDirection
		== ECarryHoldDirection::Side
		? GetOwner()->GetActorRightVector().GetSafeNormal()
		: FVector::UpVector;
	const FVector DesiredRightPalmWorld = CarrySpec.HoldDirection
		== ECarryHoldDirection::Side
		? -GetOwner()->GetActorRightVector().GetSafeNormal()
		: FVector::UpVector;
	const auto MeasureCalibratedCarryFrame = [Mesh](
		const FName Wrist, const FVector& PalmAxisInWrist,
		const FVector& FingerAxisInWrist, const FVector& DesiredPalmWorld,
		float& OutPalmAngleDegrees, float& OutFingerUpAngleDegrees)
	{
		const FQuat WristRotation = Mesh->GetBoneTransform(
			Wrist, ERelativeTransformSpace::RTS_World).GetRotation();
		const FVector ActualPalm = WristRotation.RotateVector(
			PalmAxisInWrist).GetSafeNormal();
		const FVector ActualFinger = WristRotation.RotateVector(
			FingerAxisInWrist).GetSafeNormal();
		if (ActualPalm.IsNearlyZero() || ActualFinger.IsNearlyZero()) return;
		OutPalmAngleDegrees = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(
			FVector::DotProduct(ActualPalm, DesiredPalmWorld), -1.0f, 1.0f)));
		OutFingerUpAngleDegrees = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(
			FVector::DotProduct(ActualFinger, FVector::UpVector), -1.0f, 1.0f)));
	};
	MeasureCalibratedCarryFrame(LeftWrist, LeftPalmAxisInWrist,
		LeftFingerAxisInWrist, DesiredLeftPalmWorld,
		Status.LeftPalmAngleErrorDegrees, Status.LeftFingerUpAngleErrorDegrees);
	MeasureCalibratedCarryFrame(RightWrist, RightPalmAxisInWrist,
		RightFingerAxisInWrist, DesiredRightPalmWorld,
		Status.RightPalmAngleErrorDegrees, Status.RightFingerUpAngleErrorDegrees);
	if (CarryPhase == ECarryPhase::Release
		&& CarryPhaseElapsedSeconds >= CarrySpec.ReleaseDurationSeconds)
	{
		if (bCarryReleaseZeroPosePresented)
		{
			FinishCarry();
			return;
		}
		// Present one complete zero-IK skeletal frame before tearing down the
		// interaction instance on the next tick.
		bCarryReleaseZeroPosePresented = true;
	}
	if (CarryPhase == ECarryPhase::Reach && !bEntryTransitionActive
		&& CarryPhaseElapsedSeconds > CarrySpec.ReachDurationSeconds * 5.0f + 1.0f)
	{
		Fail(TEXT("Carry grasp unreachable after bounded posture adaptation"));
		return;
	}
	if (CarryPhase == ECarryPhase::Reach && !bEntryTransitionActive
		&& bCarryReachHeightResolved
		&& CarryReachContactElapsedSeconds >= CarrySpec.ReachDurationSeconds)
	{
		// Lifting is gated on simultaneous two-hand contact. A single reachable
		// hand can never take ownership of the object.
		// Wrist samples come from the previous skeletal evaluation. The bottom
		// contact must remain close in either grip mode; do not acquire a box
		// simply because one palm happens to be within an old permissive radius.
		const float ContactTolerance = CarrySpec.HoldDirection == ECarryHoldDirection::Side
			? FMath::Min(CarrySpec.SideContactToleranceCm, 4.0f) : 4.0f;
		bool bBothHandsContact =
			Status.LeftHandErrorCm <= ContactTolerance
			&& Status.RightHandErrorCm <= ContactTolerance;
		if (!IsPhysicalCarry()
			&& CarrySpec.HoldDirection == ECarryHoldDirection::Bottom)
		{
			const FCarrySkinContactResult Skin = InteractionAnimInstance->GetCarrySkinContact();
			const FTransform MeshTransform = Mesh->GetComponentTransform();
			bBothHandsContact = Skin.bValid;
			for (int32 Hand = 0; Hand < 2 && bBothHandsContact; ++Hand)
				bBothHandsContact = Skin.MinimumGapCm[Hand] >= -0.02f
					&& Skin.PalmGapCm[Hand] >= -0.02f && Skin.PalmGapCm[Hand] <= 0.8f
					&& Skin.FingerPadMaxGapCm[Hand] <= 0.6f
					&& FVector::Dist(Mesh->GetSocketLocation(Hand == 0 ? LeftWrist : RightWrist),
						MeshTransform.TransformPosition(Skin.WristTargets[Hand])) <= ContactTolerance;
		}
		CarryStableContactFrames = bBothHandsContact ? CarryStableContactFrames + 1 : 0;
		if (CarryStableContactFrames >= 2)
		{
			if (!ConfigureCarryTarget())
			{
				Fail(TEXT("Could not acquire carry target after two-hand contact"));
				return;
			}
			// Capture the contact frame before swapping from the pickup clip to
			// the carry idle clip. This prevents the first lift pose change from
			// redefining the object-to-wrist relationship.
			const FVector ContactShoulderMidpoint = 0.5f * (
				Mesh->GetBoneLocation(LeftShoulder, EBoneSpaces::WorldSpace)
				+ Mesh->GetBoneLocation(RightShoulder, EBoneSpaces::WorldSpace));
			// Store this in the owner frame so navigation turns transport the load
			// with the shoulder girdle. BeginCarryTravel refreshes it after lift.
			CarryObjectShoulderOffset = Owner->GetActorTransform()
				.InverseTransformVectorNoScale(Target->GetActorLocation()
					- ContactShoulderMidpoint);
			bCarryObjectShoulderOffsetInitialized = true;
			if (CarrySpec.bPickupAnimationContainsLift)
			{
				// The searched pickup sequence owns the contact-to-upright motion.
				// Rewind the contact pose and advance the authored lift at the task
				// duration; object interpolation below uses the same normalized time.
				InteractionAnimInstance->SetPosition(0.0f, false);
				InteractionAnimInstance->SetReverse(false);
				InteractionAnimInstance->SetPlayRate(
					CarryPickupSequence->GetPlayLength()
					/ CarrySpec.LiftDurationSeconds);
				InteractionAnimInstance->SetPlaying(true);
			}
			else if (CarryIdleSequence)
			{
				// The pickup clip only supplies the crouched support pose. Synthesize
				// the missing crouch-to-stand motion by blending into a stationary
				// upright carry pose for exactly as long as the object is lifted.
				// Keep the terminal pickup pose as a stable blend source. During lift,
				// advance only far enough toward the upright carry animation for the
				// requested object height; low carry therefore retains a natural crouch.
				InteractionAnimInstance->RequestManualPoseBlend(0.0f, true);
				if (!LoadCarryAnimation(CarrySpec.IdleAnimationAsset, false))
				{
					Fail(TEXT("Carry upright pose became unavailable during lift"));
					return;
				}
				InteractionAnimInstance->SetPosition(0.0f, false);
				InteractionAnimInstance->SetPlaying(false);
			}
			CarryPhase = ECarryPhase::Lift;
			bCarryLiftExitBlendArmed = false;
			CarryPhaseElapsedSeconds = 0.0f;
			Status.Phase = TEXT("lift");
		}
		else if (CarryPhaseElapsedSeconds >= CarrySpec.ReachDurationSeconds * 5.0f)
		{
			const FTransform FailureComponentTransform = Mesh->GetComponentTransform();
			const FVector FailureLeftTargetWorld =
				FailureComponentTransform.TransformPosition(LeftTarget);
			const FVector FailureRightTargetWorld =
				FailureComponentTransform.TransformPosition(RightTarget);
			UE_LOG(LogTemp, Error,
				TEXT("[SimInteraction] carry contact geometry left_wrist=%s left_target=%s right_wrist=%s right_target=%s"),
				*Mesh->GetBoneLocation(LeftWrist, EBoneSpaces::WorldSpace).ToCompactString(),
				*FailureLeftTargetWorld.ToCompactString(),
				*Mesh->GetBoneLocation(RightWrist, EBoneSpaces::WorldSpace).ToCompactString(),
				*FailureRightTargetWorld.ToCompactString());
			Fail(FString::Printf(
				TEXT("Both carry hands did not reach the object (left %.1f cm, right %.1f cm)"),
				Status.LeftHandErrorCm, Status.RightHandErrorCm));
			return;
		}
	}
	Status.TargetSpeedCmPerSecond = DeltaTime > KINDA_SMALL_NUMBER
		? FVector::Distance(TargetBefore, Target->GetActorLocation()) / DeltaTime : 0.0f;
	if (IsPhysicalCarry())
	{
		if (!UpdatePhysicalCarryGripStatus()) return;
		ApplyPhysicalCarryTranslationDrive();
		ApplyPhysicalCarryOrientationDrive();
		UpdateTargetRuntimeStatus();
	}
	Status.AnimationTimeSeconds = InteractionAnimInstance->GetCurrentTime();
	if (bCarryTravelPendingAnimationReset)
	{
		// PlayAnim can switch the looping retreat clip on the following
		// skeletal update. Do not report travel until its cursor has reset.
		if (CarryPhase == ECarryPhase::Travel
			&& Status.AnimationTimeSeconds > 2.0f * DeltaTime)
		{
			Status.Phase = TEXT("carry_transition");
		}
		else
		{
			bCarryTravelPendingAnimationReset = false;
		}
	}
}
