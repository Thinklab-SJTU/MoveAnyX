#include "FetchInteractionComponent.h"
#include "HumanoidRig.h"
#include "FetchInteractionAnimInstance.h"
#include "HumanoidPathMovement.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"
#include "Engine/SkeletalMesh.h"
#include "Components/SkeletalMeshComponent.h"
#include "Components/PrimitiveComponent.h"
#include "Components/CapsuleComponent.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "AIController.h"
#include "Navigation/PathFollowingComponent.h"
#include "NavigationPath.h"
#include "DrawDebugHelpers.h"

namespace
{
	FName HandBone(const USkeletalMeshComponent* Mesh, bool bLeft, const TCHAR* Role)
	{
		const auto* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
		return Asset ? HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, Role)) : NAME_None;
	}
	bool Sample(UAnimSequence* Sequence, FName Bone, float Time, FTransform& Out, USkeletalMeshComponent* Mesh)
	{
		if (!Mesh || !Mesh->GetSkeletalMeshAsset() || !Sequence) return false;
		const FTransform ComponentWorld = Mesh->GetComponentTransform();
		FTransform World;
		if (!HumanoidRig::SampleAnchoredBoneWorld(*Mesh->GetSkeletalMeshAsset(), *Sequence, Bone,
			Time, ComponentWorld, World, true)) return false;
		Out = World.GetRelativeTransform(ComponentWorld);
		return true;
	}

	UAnimSequence* Load(const FString& Path)
	{
		return Path.IsEmpty() ? nullptr : LoadObject<UAnimSequence>(nullptr, *Path);
	}
	bool GripGoal(USkeletalMeshComponent* Mesh, AActor* Target, const FFetchInteractionSpec& Spec,
		const FTransform& MeshToWorld, FVector& Out, bool* Opposition = nullptr)
	{
		if (Opposition) *Opposition = false;
		Out = Target->GetActorLocation()+Target->GetActorQuat().RotateVector(Spec.GripOffset);
		if (!Spec.bSurfaceGrip) return true;
		auto* Body = Cast<UPrimitiveComponent>(Target->GetRootComponent());
		if (!Body) return false;
		auto* Sequence = Load(Spec.PickupAnimationAsset);
		auto Bone = [&](const TCHAR* Role, FTransform& T) {
			return Sample(Sequence, HandBone(Mesh, Spec.bLeftHand, Role), Spec.PickupContactTime, T, Mesh);
		};
		FTransform Wrist;
		if (!Bone(TEXT("wrist"), Wrist)) return false;
		FTransform ThumbEnd, IndexEnd;
		if (Bone(TEXT("thumb3"), ThumbEnd) && Bone(TEXT("index3"), IndexEnd))
		{
			const float Opening = MeshToWorld.TransformVector(ThumbEnd.GetLocation()-IndexEnd.GetLocation()).Size();
		if (Opening > 1.f)
		{
			// A curled opposition grasp surrounds the object. A palm-surface
			// offset places it beside the empty finger ring instead.
			const auto Bounds = Body->CalcBounds(Body->GetComponentTransform());
			const float Width = 2.f*FMath::Min(Bounds.BoxExtent.X, Bounds.BoxExtent.Y);
			// Motion-search clips often begin with an open hand even for a small
			// pickup.  A narrow object can still use a stable thumb-index pinch;
			// select it explicitly and let the task finger curl close the gap.
			const bool bAuthoredPinch = Opening < 8.0f;
			const bool bSmallObjectPinch = Width <= 6.0f;
			if (!bAuthoredPinch && !bSmallObjectPinch) return false;
			if (Width > FMath::Max(Opening*.8f, 6.0f)) return false; // reserve room for finger skin
				const FVector Center = (ThumbEnd.GetLocation()+IndexEnd.GetLocation())*.5f;
				Out = Bounds.Origin-MeshToWorld.TransformVector(Center-Wrist.GetLocation())
					+Target->GetActorQuat().RotateVector(Spec.GripOffset);
				if (Opposition) *Opposition = true;
				return true;
			}
		}
		FVector NearKnuckles = FVector::ZeroVector, FirstKnuckle, LastKnuckle;
		int32 NumKnuckles = 0;
		for (const TCHAR* Role : {TEXT("index1"), TEXT("middle1"), TEXT("ring1"), TEXT("pinky1")})
		{
			FTransform Knuckle;
			if (!Bone(Role, Knuckle)) continue;
			if (!NumKnuckles) FirstKnuckle = Knuckle.GetLocation();
			LastKnuckle = Knuckle.GetLocation();
			NearKnuckles += LastKnuckle;
			++NumKnuckles;
		}
		FVector Palm = FVector::ZeroVector, Offset = FVector::ZeroVector;
		if (NumKnuckles >= 2)
		{
			const FVector WristToKnuckles = NearKnuckles / NumKnuckles - Wrist.GetLocation();
			Palm = FVector::CrossProduct(FirstKnuckle - LastKnuckle, WristToKnuckles).GetSafeNormal();
			if (!Spec.bLeftHand) Palm *= -1;
			Offset = WristToKnuckles * .55f;
		}
		if (Palm.IsNearlyZero())
		{
			FVector Fingers, LocalPalm, Center;
			if (!HumanoidRig::ResolveRigidHandAxes(*Mesh->GetSkeletalMeshAsset(),
				HandBone(Mesh, Spec.bLeftHand, TEXT("wrist")), Spec.bLeftHand, Fingers, LocalPalm, &Center) ||
				Center.IsNearlyZero()) return false;
			Palm = Wrist.TransformVectorNoScale(LocalPalm);
			Offset = Wrist.TransformVector(Center);
		}
		Palm = MeshToWorld.TransformVectorNoScale(Palm).GetSafeNormal2D();
		if (Palm.IsNearlyZero()) return false;
		const FVector PalmOffset = MeshToWorld.TransformVector(Offset);
		const auto Bounds = Body->CalcBounds(Body->GetComponentTransform());
		const float Radius = FVector::DotProduct(Palm.GetAbs(), Bounds.BoxExtent);
		FVector Surface = Bounds.Origin-Palm*Radius;
		FVector CollisionPoint;
		// Prefer the actual simple collision surface. A cylinder's AABB
		// corner would otherwise leave a visible gap next to the palm.
		if (Body->GetClosestPointOnCollision(Bounds.Origin-Palm*(Radius+100.f), CollisionPoint) >= 0.f)
			Surface = CollisionPoint;
		const FVector SurfaceWrist = Surface-Palm*1.5f-PalmOffset;
		Out.X += SurfaceWrist.X-Target->GetActorLocation().X;
		Out.Y += SurfaceWrist.Y-Target->GetActorLocation().Y;
		return true;
	}

	bool IsContactAdaptationReachable(const FVector& Correction, const FFetchInteractionSpec& Spec,
		FString& OutError)
	{
		const float LateralCm = Correction.Size2D();
		const float VerticalCm = FMath::Abs(Correction.Z);
		// Navigation deliberately stops a capsule just outside a tall support.
		// For the constructed high-reach path that clearance is not an arm-contact
		// tolerance: it is consumed by the constrained IK and the final grasp still
		// must satisfy MaxContactErrorCm below.
		const float LateralAdmissionCm = Spec.MaxContactErrorCm +
			(Spec.bProceduralHighReach ? 6.0f : 0.0f);
		if (LateralCm <= LateralAdmissionCm && VerticalCm <= Spec.MaxVerticalAdaptationCm)
			return true;
		OutError = FString::Printf(TEXT("lateral %.1f cm (admission limit %.1f cm), vertical %.1f cm (height limit %.1f cm)"),
			LateralCm, LateralAdmissionCm, VerticalCm, Spec.MaxVerticalAdaptationCm);
		return false;
	}
}

UFetchInteractionComponent::UFetchInteractionComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	PrimaryComponentTick.bStartWithTickEnabled = false;
	PrimaryComponentTick.TickGroup = TG_PostPhysics;
}

FVector UFetchInteractionComponent::OpposingFingerCenter() const
{
	FVector Center = FVector::ZeroVector;
	for (const FName Bone : OpposingDigitBones) Center += Mesh->GetSocketLocation(Bone);
	return Center / OpposingDigitBones.Num();
}

FVector UFetchInteractionComponent::GraspCenter() const
{
	return (Mesh->GetSocketLocation(ThumbBone) + OpposingFingerCenter()) * .5f;
}

void UFetchInteractionComponent::ResolveHighReachStance()
{
	if (!Spec.bProceduralHighReach || !IsValid(Target)) return;
	auto* Character = Cast<ACharacter>(GetOwner());
	if (!Character || !GetWorld()) return;
	auto* Capsule = Character->GetCapsuleComponent();
	if (!Capsule) return;
	const FVector Start = Character->GetActorLocation();
	const FVector Direction = (Target->GetActorLocation()-Start).GetSafeNormal2D();
	if (Direction.IsNearlyZero()) return;
	FCollisionQueryParams QueryParams(SCENE_QUERY_STAT(FetchHighReachStance), false, Character);
	QueryParams.AddIgnoredActor(Target);
	FHitResult Hit;
	const FCollisionShape Shape = FCollisionShape::MakeCapsule(
		Capsule->GetScaledCapsuleRadius(), Capsule->GetScaledCapsuleHalfHeight());
	// Start from the actual NavMesh arrival and sweep toward the target.  This
	// finds a table/pedestal's true collision boundary, avoiding NavMesh's
	// conservative agent clearance while never teleporting through geometry.
	const FVector End = Target->GetActorLocation();
	FVector Stance = End - Direction*(Capsule->GetScaledCapsuleRadius()+2.0f);
	if (GetWorld()->SweepSingleByChannel(Hit, Start, End, FQuat::Identity,
		// Static tables commonly block Visibility while leaving Pawn queries to
		// navigation; use the furniture channel rather than the humanoid object
		// channel so the sweep sees the actual support surface.
		ECC_Visibility, Shape, QueryParams))
	{
		Stance = Hit.Location - Direction*1.0f;
	}
	Stance.Z = Start.Z;
	Character->SetActorLocation(Stance, false, nullptr, ETeleportType::TeleportPhysics);
}

FPushApproachResult UFetchInteractionComponent::ComputeApproach(
	AActor* Human, AActor* Object, const FFetchInteractionSpec& InSpec)
{
	FPushApproachResult Result;
	auto* Skel = IsValid(Human) ? Human->FindComponentByClass<USkeletalMeshComponent>() : nullptr;
	FTransform Contact;
	if (!Skel || !IsValid(Object) || Object == Human ||
		!Sample(Load(InSpec.PickupAnimationAsset), HandBone(Skel, InSpec.bLeftHand, TEXT("wrist")),
			InSpec.PickupContactTime, Contact, Skel))
	{
		Result.Error = TEXT("Fetch requires a valid humanoid, distinct target and searched pickup clip");
		return Result;
	}
	FVector Direction = (Object->GetActorLocation() - Human->GetActorLocation()).GetSafeNormal2D();
	if (Direction.IsNearlyZero()) Direction = Human->GetActorForwardVector().GetSafeNormal2D();
	const FQuat Rotation = Direction.Rotation().Quaternion();
	const FVector WristActor = Skel->GetRelativeTransform().TransformPosition(Contact.GetLocation());
	FVector DesiredWrist;
	const FTransform MeshToWorld = Skel->GetRelativeTransform()*FTransform(Rotation);
	if (!GripGoal(Skel, Object, InSpec, MeshToWorld, DesiredWrist))
	{ Result.Error = TEXT("Cannot resolve searched Fetch grasp, or target is wider than the source hand opening"); return Result; }
	Result.Location = DesiredWrist - Rotation.RotateVector(WristActor);
	Result.Location.Z = Human->GetActorLocation().Z;
	if (InSpec.bProceduralHighReach)
	{
		// A low-source wrist trajectory stands far away because it anticipates a
		// floor pickup.  For an elevated target, navigate to the closest legal
		// capsule stance instead.  Character movement still sweeps against a
		// table/pedestal, so the request cannot move the body through furniture.
		float ClearanceCm = 4.0f;
		if (const auto* Character = Cast<ACharacter>(Human))
			ClearanceCm += Character->GetCapsuleComponent()->GetScaledCapsuleRadius();
		if (const auto* Primitive = Cast<UPrimitiveComponent>(Object->GetRootComponent()))
		{
			const FBoxSphereBounds Bounds = Primitive->CalcBounds(Primitive->GetComponentTransform());
			ClearanceCm += FVector::DotProduct(Direction.GetAbs(), Bounds.BoxExtent);
		}
		const FVector CloseStance = Object->GetActorLocation() - Direction*ClearanceCm;
		Result.Location.X = CloseStance.X;
		Result.Location.Y = CloseStance.Y;
	}
	Result.PushDirection = Direction;
	Result.bValid = true;
	return Result;
}

bool UFetchInteractionComponent::Start(AActor* Object, const FFetchInteractionSpec& InSpec)
{
	Stop();
	bGripFrameInitialized = false;
	GripOppositionAxisTargetLocal = FVector::ZeroVector;
	GripSpreadAxisTargetLocal = FVector::ZeroVector;
	Status = FHumanoidInteractionStatus();
	Status.Kind = TEXT("fetch");
	Status.Phase = TEXT("reach");
	Status.Mode = EHumanoidInteractionMode::Animation;
	Spec = InSpec;
	Mesh = GetOwner()->FindComponentByClass<USkeletalMeshComponent>();
	Target = Object;
	Body = IsValid(Object) ? Cast<UPrimitiveComponent>(Object->GetRootComponent()) : nullptr;
	Pickup = Load(Spec.PickupAnimationAsset);
	Place = Load(Spec.PlaceAnimationAsset);
	Walk = Load(Spec.WalkAnimationAsset);
	const bool bNeedsPlace = Spec.bPlaceAfterHold;
	if (!Mesh || !Mesh->GetSkeletalMeshAsset() || !Body || !Pickup || (bNeedsPlace && !Place) || Object == GetOwner() ||
		!FMath::IsFinite(Spec.PickupContactTime) || Spec.PickupContactTime <= 0 ||
		Spec.PickupContactTime >= Pickup->GetPlayLength() ||
		(bNeedsPlace && (!FMath::IsFinite(Spec.PlaceReleaseTime) || Spec.PlaceReleaseTime <= 0 ||
		Spec.PlaceReleaseTime >= Place->GetPlayLength())) ||
		!FMath::IsFinite(Spec.MaxContactErrorCm) || Spec.MaxContactErrorCm <= 0 ||
		!FMath::IsFinite(Spec.MaxVerticalAdaptationCm) || Spec.MaxVerticalAdaptationCm <= 0 ||
		!FMath::IsFinite(Spec.HoldSeconds) || Spec.HoldSeconds < 0 ||
		!FMath::IsFinite(Spec.TransitionSeconds) || Spec.TransitionSeconds < 0 ||
		Spec.GripOffset.ContainsNaN() || Spec.Destination.ContainsNaN())
	{
		Fail(TEXT("Invalid Fetch target, searched clips, contact times or parameters"));
		return false;
	}
	for (UAnimSequence* Seq : {Pickup.Get(), Place.Get(), Walk.Get()})
	{
		if (Seq && (!Seq->GetSkeleton() || !Seq->GetSkeleton()->IsCompatibleMesh(Mesh->GetSkeletalMeshAsset(), true)))
		{
			Fail(TEXT("Fetch source animation is incompatible with this humanoid"));
			return false;
		}
	}
	if (Spec.bUseDestination && (!Walk || Spec.SpeedCmPerSecond <= 0 || !FMath::IsFinite(Spec.SpeedCmPerSecond)))
	{
		Fail(TEXT("Fetch travel requires a locomotion clip and positive speed"));
		return false;
	}
	const USkeletalMesh& Asset = *Mesh->GetSkeletalMeshAsset();
	WristBone = HandBone(Mesh, Spec.bLeftHand, TEXT("wrist"));
	LeftSupportBone = HumanoidRig::ResolveLeg(Asset, true).Foot;
	RightSupportBone = HumanoidRig::ResolveLeg(Asset, false).Foot;
	if (WristBone.IsNone() || (Cast<ACharacter>(GetOwner()) && (LeftSupportBone.IsNone() || RightSupportBone.IsNone())))
	{
		Fail(TEXT("Fetch requires a bound wrist and leg support landmarks for grounded characters"));
		return false;
	}
	ThumbBone = HandBone(Mesh, Spec.bLeftHand, TEXT("thumb3"));
	OpposingDigitBones.Reset();
	for (const TCHAR* Role : {TEXT("index3"), TEXT("middle3"), TEXT("ring3"), TEXT("pinky3")})
	{
		const FName Bone = HandBone(Mesh, Spec.bLeftHand, Role);
		if (!Bone.IsNone()) OpposingDigitBones.AddUnique(Bone);
	}
	SavedAnimClass = Mesh->GetAnimClass();
	if (auto* Previous = Cast<UAnimSingleNodeInstance>(Mesh->GetAnimInstance()))
	{
		SavedAnimation = Previous->GetCurrentAsset();
		SavedAnimationTime = Previous->GetCurrentTime();
		bSavedPlaying = Previous->IsPlaying();
		bSavedLooping = Previous->IsLooping();
	}
	else SavedAnimation = nullptr;
	float GroundZ = GetOwner()->GetActorLocation().Z;
	if (const auto* Character = Cast<ACharacter>(GetOwner()))
		GroundZ -= Character->GetCapsuleComponent()->GetScaledCapsuleHalfHeight();
	GroundJointOffsetCm = FMath::Min(Mesh->GetSocketLocation(LeftSupportBone).Z,
		Mesh->GetSocketLocation(RightSupportBone).Z) - GroundZ;
	FRotator Facing = GetOwner()->GetActorRotation();
	Facing.Yaw = Spec.FacingYaw;
	GetOwner()->SetActorRotation(Facing);
	ResolveHighReachStance();
	SavedMode = static_cast<uint8>(Mesh->GetAnimationMode());
	SavedPoseTick = static_cast<uint8>(Mesh->VisibilityBasedAnimTickOption);
	SavedMeshTransform = Mesh->GetRelativeTransform();
	SavedObjectTransform = Target->GetActorTransform();
	bSavedPhysics = Body->IsSimulatingPhysics();
	SavedCollision = Body->GetCollisionEnabled();
	FPoseSnapshot Entry;
	Mesh->SnapshotPose(Entry);
	bOwnsPose = true;
	Mesh->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
	Mesh->SetAnimationMode(EAnimationMode::AnimationBlueprint);
	Mesh->SetAnimInstanceClass(UFetchInteractionAnimInstance::StaticClass());
	Anim = Cast<UFetchInteractionAnimInstance>(Mesh->GetAnimInstance());
	if (!Anim) { Fail(TEXT("Could not create Fetch animation instance")); return false; }
	Anim->SetInteractionHandMask(Spec.bLeftHand, !Spec.bLeftHand);
	Anim->SetConstrainRealBoneLengths(true);
	Anim->SetTaskStableArmBasis(Spec.bProceduralHighReach);
	Anim->SetLockHorizontalTranslation(true);
	Play(Pickup);
	FTransform ContactWrist;
	if (!GripGoal(Mesh, Target, Spec, Mesh->GetComponentTransform(), PickupGoal, &bOppositionGrip) ||
		!SampleGrounded(Pickup, Spec.PickupContactTime, ContactWrist))
	{ Fail(TEXT("Cannot resolve Fetch pickup contact geometry")); return false; }
	PickupCorrection = PickupGoal-ContactWrist.GetLocation();
	OppositionContactRadiusCm = 0.0f;
	if (bOppositionGrip)
	{
		const FBoxSphereBounds Bounds = Body->CalcBounds(Body->GetComponentTransform());
		// Use the minor horizontal half-extent.  The object can be a tall bottle,
		// but the fingers must close around its diameter, never its height.
		OppositionContactRadiusCm = FMath::Clamp(
			FMath::Min(Bounds.BoxExtent.X, Bounds.BoxExtent.Y) + 0.35f,
			0.5f, 4.0f);
	}
	FString PickupAdaptationError;
	if (!IsContactAdaptationReachable(PickupCorrection, Spec, PickupAdaptationError))
	{
		Fail(FString::Printf(TEXT("Fetch pickup adaptation exceeds safe limits: %s; correction=%s"),
			*PickupAdaptationError, *PickupCorrection.ToString()));
		return false;
	}
	// The library's validated source clip reaches toward the floor.  Do not
	// replay its deep hip/knee flexion when the actual object is around waist
	// height: retain the arrival body and let the selected, bone-length-limited
	// arm solve the elevated contact.  A target may still be below a standing
	// shoulder once the capsule clearance is included.  The high-reach approach
	// first closes the horizontal gap, then the constrained anatomical arm owns
	// the remaining reach; at waist height there is no reason to preserve the
	// source clip's floor-pickup crouch.
	const float PickupHeightCm = PickupGoal.Z-GroundZ;
	PickupBodyAuthoredAlpha = FMath::Lerp(1.0f, 0.06f,
		FMath::SmoothStep(15.0f, 55.0f, PickupHeightCm));
	if (PickupBodyAuthoredAlpha < 1.0f-KINDA_SMALL_NUMBER)
	{
		// Keep the captured arrival pose as the source explicitly.  The generic
		// manual API captures the previous proxy frame, which can be the already
		// crouched animation after an anim-instance swap.
		Anim->RequestManualPoseBlendFromSnapshot(Entry, PickupBodyAuthoredAlpha, true);
	}
	else
	{
		Anim->RequestPoseBlendFromSnapshot(Entry, Spec.TransitionSeconds);
	}
	Elapsed = PhaseElapsed = 0;
	Status.State = EHumanoidInteractionState::Active;
	Status.TargetName = Target->GetName();
	Status.bUseDestination = Spec.bUseDestination;
	Status.Destination = Spec.Destination;
	SetComponentTickEnabled(true);
	return true;
}

void UFetchInteractionComponent::Play(UAnimSequence* Sequence, bool bLoop)
{
	Anim->SetAnimationAsset(Sequence, bLoop, 1.0f);
	Anim->SetPlaying(false);
	Anim->SetPosition(0, false);
	PhaseElapsed = 0;
	RefreshPose();
}

void UFetchInteractionComponent::RefreshPose()
{
	Mesh->TickAnimation(0, false);
	Mesh->RefreshBoneTransforms();
	if (const auto* Character = Cast<ACharacter>(GetOwner()))
	{
		const float GroundZ = Character->GetActorLocation().Z - Character->GetCapsuleComponent()->GetScaledCapsuleHalfHeight();
		const float JointZ = FMath::Min(Mesh->GetSocketLocation(LeftSupportBone).Z,
			Mesh->GetSocketLocation(RightSupportBone).Z);
		Mesh->AddWorldOffset(FVector(0, 0, GroundZ + GroundJointOffsetCm - JointZ));
	}
	if (bAttached && bOppositionGrip && IsValid(Target))
	{
		const FVector Center = GraspCenter();
		// A bottle standing on its support must not inherit the wrist's roll and
		// become a horizontal handle at attachment time.  Keep its pickup-world
		// orientation while the hand closes around the narrow vertical body.
		Target->SetActorRotation(SavedObjectTransform.GetRotation(), ETeleportType::TeleportPhysics);
		Target->SetActorLocation(Center+Target->GetActorQuat().RotateVector(GripCenterToActorLocal));
	}
}

bool UFetchInteractionComponent::SampleGrounded(UAnimSequence* Sequence, float Time, FTransform& Out, FName Bone) const
{
	if (!Sample(Sequence, Bone.IsNone() ? WristBone : Bone, Time, Out, Mesh)) return false;
	Out *= Mesh->GetComponentTransform();
	if (const auto* Character = Cast<ACharacter>(GetOwner()))
	{
		FTransform LeftFoot, RightFoot;
		if (!Sample(Sequence, LeftSupportBone, Time, LeftFoot, Mesh) ||
			!Sample(Sequence, RightSupportBone, Time, RightFoot, Mesh)) return false;
		const float SampleFootZ = FMath::Min((LeftFoot*Mesh->GetComponentTransform()).GetLocation().Z,
			(RightFoot*Mesh->GetComponentTransform()).GetLocation().Z);
		const float GroundZ = Character->GetActorLocation().Z - Character->GetCapsuleComponent()->GetScaledCapsuleHalfHeight();
		Out.AddToTranslation(FVector(0, 0, GroundZ+GroundJointOffsetCm-SampleFootZ));
	}
	return true;
}

bool UFetchInteractionComponent::PredictReleaseLocation(const FTransform& Relative,
	const FTransform& WristWorld, FVector& Out) const
{
	const FTransform ObjectWorld = Relative*WristWorld;
	Out = ObjectWorld.GetLocation();
	if (!bOppositionGrip) return true;
	FTransform Thumb;
	if (ThumbBone.IsNone() || OpposingDigitBones.IsEmpty() ||
		!SampleGrounded(Place, Spec.PlaceReleaseTime, Thumb, ThumbBone)) return false;
	FVector Center = FVector::ZeroVector;
	for (const FName Bone : OpposingDigitBones)
	{
		FTransform Tip;
		if (!SampleGrounded(Place, Spec.PlaceReleaseTime, Tip, Bone)) return false;
		Center += Tip.GetLocation();
	}
	Out = (Thumb.GetLocation() + Center / OpposingDigitBones.Num()) * .5f +
		ObjectWorld.GetRotation().RotateVector(GripCenterToActorLocal);
	return true;
}

void UFetchInteractionComponent::Release()
{
	if (bAttached && IsValid(Target))
	{
		Target->DetachFromActor(FDetachmentTransformRules::KeepWorldTransform);
		if (Body)
		{
			Body->SetCollisionEnabled(SavedCollision);
			Body->SetSimulatePhysics(bSavedPhysics);
			if (bSavedPhysics) { Body->SetPhysicsLinearVelocity(FVector::ZeroVector); Body->SetPhysicsAngularVelocityInDegrees(FVector::ZeroVector); }
		}
	}
	bAttached = false;
	Status.bTargetAttached = false;
}

void UFetchInteractionComponent::Restore()
{
	if (bOwnsPose && Mesh)
	{
		Mesh->SetRelativeTransform(SavedMeshTransform);
		Mesh->VisibilityBasedAnimTickOption = static_cast<EVisibilityBasedAnimTickOption>(SavedPoseTick);
		Mesh->SetAnimationMode(static_cast<EAnimationMode::Type>(SavedMode));
		if (SavedAnimClass) Mesh->SetAnimInstanceClass(SavedAnimClass);
		if (SavedAnimation)
		{
			if (auto* Previous = Cast<UAnimSingleNodeInstance>(Mesh->GetAnimInstance()))
			{
				Previous->SetAnimationAsset(SavedAnimation, bSavedLooping, 1.0f);
				Previous->SetPosition(SavedAnimationTime, false);
				Previous->SetPlaying(bSavedPlaying);
			}
		}
	}
	bOwnsPose = false;
	SetComponentTickEnabled(false);
}

void UFetchInteractionComponent::Fail(const FString& Error)
{
	Release();
	Restore();
	Status.State = EHumanoidInteractionState::Failed;
	Status.Error = Error;
}

void UFetchInteractionComponent::Stop()
{
	if (bOwnsPose)
	{
		if (auto* Character = Cast<ACharacter>(GetOwner()))
			if (auto* AI = Cast<AAIController>(Character->GetController())) AI->StopMovement();
		Release();
		Restore();
		Status.State = EHumanoidInteractionState::Stopped;
	}
}

void UFetchInteractionComponent::EndPlay(const EEndPlayReason::Type Reason)
{
	Stop();
	Super::EndPlay(Reason);
}

bool UFetchInteractionComponent::BeginTravel()
{
	auto* Character = Cast<ACharacter>(GetOwner());
	if (!Character) return false;
	if (!Character->GetController()) Character->SpawnDefaultController();
	auto* AI = Cast<AAIController>(Character->GetController());
	if (!AI) return false;
	HumanoidPathMovement::Configure(*Character, Spec.SpeedCmPerSecond);
	Character->GetCharacterMovement()->RotationRate.Yaw = Spec.TurnRateDegreesPerSecond;
	FVector ExpectedObject = Target->GetActorLocation();
	if (Spec.bPlaceAfterHold)
	{
		FTransform ReleaseWrist;
		if (!SampleGrounded(Place, Spec.PlaceReleaseTime, ReleaseWrist)) return false;
		const FTransform ObjectInWrist = Target->GetActorTransform().GetRelativeTransform(Mesh->GetSocketTransform(WristBone));
		if (!PredictReleaseLocation(ObjectInWrist, ReleaseWrist, ExpectedObject)) return false;
	}
	FVector Goal = GetOwner()->GetActorLocation() + Spec.Destination - ExpectedObject;
	Goal.Z = GetOwner()->GetActorLocation().Z;
	TravelGoal = Goal;
	if (AI->MoveToLocation(Goal, 3.0f, false, true, true, false, nullptr, false) == EPathFollowingRequestResult::Failed) return false;
	Anim->CaptureHoldingArm(Spec.bLeftHand);
	Anim->ClearInteractionTargets();
	Play(Walk, true);
	Status.Phase = TEXT("carry");
	// Measure authored path length, not net displacement: loop endpoints may coincide.
	WalkReferenceSpeed = 0;
	FTransform Previous;
	const FName Root = HumanoidRig::ResolveBone(*Mesh->GetSkeletalMeshAsset(), TEXT("pelvis"));
	const int32 RootIndex = Walk->GetSkeleton()->GetReferenceSkeleton().FindBoneIndex(Root);
	if (RootIndex != INDEX_NONE)
	{
		for (int32 I = 0; I <= 60; ++I)
		{
			FTransform Current = FTransform::Identity;
			const auto& Ref = Walk->GetSkeleton()->GetReferenceSkeleton();
			// Pelvis translation alone can contain only sway. Include every
			// ancestor, as in the existing Push motion-profile measurement.
			for (int32 Bone = RootIndex; Bone != INDEX_NONE; Bone = Ref.GetParentIndex(Bone))
			{
				FTransform Local;
				Walk->GetBoneTransform(Local, FSkeletonPoseBoneIndex(Bone),
					FAnimExtractContext(Walk->GetPlayLength()*I/60.0, false), false);
				Current *= Local;
			}
			if (I) WalkReferenceSpeed += FVector::Dist2D(Current.GetLocation(), Previous.GetLocation());
			Previous = Current;
		}
		WalkReferenceSpeed /= FMath::Max(Walk->GetPlayLength(), .001f);
	}
	if (WalkReferenceSpeed < 1.0f) { AI->StopMovement(); return false; }
	return true;
}

void UFetchInteractionComponent::BeginPlace()
{
	FTransform ReleaseWrist;
	if (!SampleGrounded(Place, Spec.PlaceReleaseTime, ReleaseWrist)) { Fail(TEXT("Cannot sample Fetch place wrist")); return; }
	const FTransform Relative = Target->GetActorTransform().GetRelativeTransform(Mesh->GetSocketTransform(WristBone));
	FVector Expected;
	if (!PredictReleaseLocation(Relative, ReleaseWrist, Expected))
	{ Fail(TEXT("Cannot sample Fetch release grasp center")); return; }
	const FVector Goal = Spec.bUseDestination ? Spec.Destination : SavedObjectTransform.GetLocation();
	PlaceCorrection = Goal - Expected;
	FString PlaceAdaptationError;
	if (!IsContactAdaptationReachable(PlaceCorrection, Spec, PlaceAdaptationError))
	{
		Fail(FString::Printf(TEXT("Searched placement adaptation exceeds safe limits: %s; expected=%s goal=%s correction=%s"),
			*PlaceAdaptationError, *Expected.ToString(), *Goal.ToString(), *PlaceCorrection.ToString()));
		return;
	}
	PlaceStartLocation = Mesh->GetRelativeLocation();
	Anim->ClearHoldingArm();
	Anim->ClearInteractionTargets();
	Anim->RequestPoseBlend(Spec.TransitionSeconds);
	Play(Place);
	Status.Phase = TEXT("place");
}

void UFetchInteractionComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
	if (!bOwnsPose || !Anim || !IsValid(Target)) { if (bOwnsPose) Fail(TEXT("Fetch target disappeared")); return; }
	Elapsed += DeltaTime;
	PhaseElapsed += DeltaTime;
	if (Status.Phase == TEXT("reach") || Status.Phase == TEXT("lift"))
	{
		FTransform GroundedAuthored;
		if (!SampleGrounded(Pickup, FMath::Min(PhaseElapsed, Pickup->GetPlayLength()),
			GroundedAuthored))
		{
			Fail(TEXT("Cannot sample grounded Fetch wrist during reach"));
			return;
		}
		const float Alpha = FMath::SmoothStep(0.f, 1.f, FMath::Clamp(PhaseElapsed/Spec.PickupContactTime, 0.f, 1.f));
		if (PickupBodyAuthoredAlpha < 1.0f-KINDA_SMALL_NUMBER)
		{
			// Retain the height-selected torso posture throughout the reach.  The
			// selected arm is solved separately below, so this does not make the
			// object follow a stale hand pose.
			Anim->SetManualPoseBlendAlpha(PickupBodyAuthoredAlpha);
		Anim->SetBodyLoweringCm(0.0f);
		}
		// PickupCorrection is calculated against SampleGrounded at Start.  Keep
		// the animated wrist in that same grounded world frame before converting
		// it back to component space for the AnimInstance.  Mixing an ungrounded
		// source wrist here introduced a persistent ~28 cm vertical error and
		// forced the body to compensate by crouching.
		const FVector Effector = Mesh->GetComponentTransform().InverseTransformPosition(
			GroundedAuthored.GetLocation()) + Mesh->GetComponentTransform().InverseTransformVectorNoScale(
			PickupCorrection*Alpha);
		const float GripCurl = bOppositionGrip ? Alpha : 0.0f;
		Anim->SetInteractionTargets(Effector, Effector, FVector::ForwardVector, FVector::ForwardVector,
			FVector::UpVector, FVector::ForwardVector, FVector::ForwardVector, FVector::UpVector, FVector::UpVector,
			Alpha, 0.f, 1.f, true, Spec.bLeftHand ? GripCurl : 0.0f,
			Spec.bLeftHand ? 0.0f : GripCurl, false, true, true);
		if (bOppositionGrip && OppositionContactRadiusCm > KINDA_SMALL_NUMBER && Alpha > 0.15f)
		{
			const FVector GripCenter = bAttached ? Target->GetActorLocation() : PickupGoal;
			const FVector ThumbTip = Mesh->GetSocketLocation(ThumbBone);
			const FVector FingerCenter = OpposingFingerCenter();
			// A grasp has one stable opposition axis: the thumb closes from one side
			// and the four long digits close from the other.  Do not independently
			// project five arbitrary rays, because that can put the thumb and index
			// on the same side of a small prop as the hand pose changes.
			FVector OppositionAxis = (FingerCenter - ThumbTip).GetSafeNormal();
			if (OppositionAxis.IsNearlyZero())
			{
				OppositionAxis = (Mesh->GetSocketLocation(WristBone) - GripCenter).GetSafeNormal();
			}
			if (OppositionAxis.IsNearlyZero()) OppositionAxis = Mesh->GetRightVector();
			FVector SpreadAxis = Mesh->GetSocketLocation(OpposingDigitBones[0]) - Mesh->GetSocketLocation(OpposingDigitBones.Last());
			SpreadAxis -= OppositionAxis * FVector::DotProduct(SpreadAxis, OppositionAxis);
			if (!SpreadAxis.Normalize())
			{
				SpreadAxis = FVector::CrossProduct(OppositionAxis, Mesh->GetUpVector()).GetSafeNormal();
			}
			// Capture the opening hand's opposition plane once, in the prop's local
			// frame.  Re-estimating it from already-solved fingertips makes a closed
			// hand feed back into its own targets and can produce frame-to-frame
			// twisting.  Target-local storage follows the prop while it is attached.
			if (!bGripFrameInitialized)
			{
				const FTransform TargetToWorld = Target->GetActorTransform();
				GripOppositionAxisTargetLocal = TargetToWorld.InverseTransformVectorNoScale(OppositionAxis).GetSafeNormal();
				GripSpreadAxisTargetLocal = TargetToWorld.InverseTransformVectorNoScale(SpreadAxis).GetSafeNormal();
				bGripFrameInitialized = !GripOppositionAxisTargetLocal.IsNearlyZero()
					&& !GripSpreadAxisTargetLocal.IsNearlyZero();
			}
			if (bGripFrameInitialized)
			{
				const FTransform TargetToWorld = Target->GetActorTransform();
				OppositionAxis = TargetToWorld.TransformVectorNoScale(GripOppositionAxisTargetLocal).GetSafeNormal();
				SpreadAxis = TargetToWorld.TransformVectorNoScale(GripSpreadAxisTargetLocal);
				SpreadAxis -= OppositionAxis * FVector::DotProduct(SpreadAxis, OppositionAxis);
				if (!SpreadAxis.Normalize())
					SpreadAxis = FVector::CrossProduct(OppositionAxis, Mesh->GetUpVector()).GetSafeNormal();
			}
			const auto ContactTarget = [&](const FVector& Direction)
			{
				FVector Surface;
				// Ray from each anatomical fingertip toward the object.  This uses
				// the actual simple-collision shape.  The direction comes from the
				// shared grasp frame above, so contact remains anatomically opposed.
				if (!bAttached && Body->GetClosestPointOnCollision(
					GripCenter+Direction*100.0f, Surface) >= 0.0f)
				{
					return Surface+Direction*0.35f; // bone centre sits just outside skin contact
				}
				return GripCenter+Direction*OppositionContactRadiusCm;
			};
			const FTransform MeshToWorld = Mesh->GetComponentTransform();
			const float FingerAlpha = FMath::SmoothStep(0.15f, 1.0f, Alpha);
			Anim->SetHandGripTargets(!Spec.bLeftHand,
				MeshToWorld.InverseTransformPosition(ContactTarget(-OppositionAxis)),
				MeshToWorld.InverseTransformPosition(ContactTarget((OppositionAxis + SpreadAxis * 0.22f).GetSafeNormal())),
				MeshToWorld.InverseTransformPosition(ContactTarget((OppositionAxis + SpreadAxis * 0.07f).GetSafeNormal())),
				MeshToWorld.InverseTransformPosition(ContactTarget((OppositionAxis - SpreadAxis * 0.07f).GetSafeNormal())),
				MeshToWorld.InverseTransformPosition(ContactTarget((OppositionAxis - SpreadAxis * 0.22f).GetSafeNormal())),
				FingerAlpha);
		}
		Anim->SetPosition(FMath::Min(PhaseElapsed, Pickup->GetPlayLength()), false);
		RefreshPose();
		if (!bAttached && PhaseElapsed >= Spec.PickupContactTime)
		{
			const FVector Hand = Mesh->GetSocketLocation(WristBone);
			const FVector Goal = PickupGoal;
			const float Error = FVector::Distance(Hand, Goal);
			if (Spec.bLeftHand) Status.LeftHandErrorCm = Error; else Status.RightHandErrorCm = Error;
			// Height adaptation is an admission criterion.  Once the constrained
			// arm IK has run, the actual grasp must still close at the normal
			// contact tolerance; otherwise a large vertical allowance could attach
			// an object to a hand that never reached it.
			if (Error > Spec.MaxContactErrorCm)
			{
				FTransform DebugSample;
				Sample(Pickup, WristBone, PhaseElapsed, DebugSample, Mesh);
				Fail(FString::Printf(TEXT("Fetch contact residual %.1f cm exceeds %.1f cm after constrained IK; wrist=%s goal=%s actor=%s sampled=%s mesh_relative=%s"),
					Error, Spec.MaxContactErrorCm, *Hand.ToString(), *Goal.ToString(), *GetOwner()->GetActorLocation().ToString(),
					*Mesh->GetComponentTransform().TransformPosition(DebugSample.GetLocation()).ToString(),
					*Mesh->GetRelativeLocation().ToString()));
				return;
			}
			Body->SetSimulatePhysics(false);
			Body->SetCollisionEnabled(ECollisionEnabled::NoCollision);
			if (!Target->AttachToComponent(Mesh, FAttachmentTransformRules::KeepWorldTransform, WristBone))
			{ Body->SetCollisionEnabled(SavedCollision); Body->SetSimulatePhysics(bSavedPhysics); Fail(TEXT("Fetch hand attachment failed")); return; }
			bAttached = true;
			if (bOppositionGrip)
			{
				const FVector Center = GraspCenter();
				// All available constrained digit tips contribute to the attachment
				// center, so a narrow bottle cannot follow a thumb-index pinch while
				// the remaining digits visibly float away.
				Target->SetActorLocation(Center, false, nullptr, ETeleportType::TeleportPhysics);
				GripCenterToActorLocal = FVector::ZeroVector;
			}
			Status.bTargetAttached = true;
			Status.Phase = TEXT("lift");
		}
		if (PhaseElapsed >= Pickup->GetPlayLength())
		{
			Status.Phase = TEXT("hold");
			PhaseElapsed = 0;
		}
	}
	else if (Status.Phase == TEXT("hold") && PhaseElapsed >= Spec.HoldSeconds)
	{
		if (Spec.bUseDestination && !Status.bDestinationReached) { if (!BeginTravel()) Fail(TEXT("Fetch navigation or locomotion stride profile unavailable")); }
		else if (Spec.bPlaceAfterHold) BeginPlace();
	}
	else if (Status.Phase == TEXT("carry"))
	{
		auto* Character = Cast<ACharacter>(GetOwner());
		auto* AI = Character ? Cast<AAIController>(Character->GetController()) : nullptr;
		if (!AI) { Fail(TEXT("Fetch navigation controller lost")); return; }
		if (Spec.bDrawDebug && AI->GetPathFollowingComponent())
		{
			const FNavPathSharedPtr Path = AI->GetPathFollowingComponent()->GetPath();
			if (Path.IsValid())
			{
				const auto& Points = Path->GetPathPoints();
				for (int32 I = 1; I < Points.Num(); ++I)
					DrawDebugLine(GetWorld(), Points[I-1].Location + FVector(0,0,4),
						Points[I].Location + FVector(0,0,4), FColor::Cyan, false, 0.f, 0, 2.f);
			}
		}
		const float Speed = GetOwner()->GetVelocity().Size2D();
		Status.HumanoidSpeedCmPerSecond = Speed;
		Status.AnimationReferenceSpeedCmPerSecond = WalkReferenceSpeed;
		Status.AnimationPlayRate = FMath::Clamp(Speed/WalkReferenceSpeed, 0.0f, 3.0f);
		Status.AnimationTimeSeconds = FMath::Fmod(Status.AnimationTimeSeconds + DeltaTime*Status.AnimationPlayRate, Walk->GetPlayLength());
		Anim->SetPosition(Status.AnimationTimeSeconds, false);
		RefreshPose();
		Status.DestinationRemainingDistanceCm = FVector::Dist2D(GetOwner()->GetActorLocation(), TravelGoal);
		if (AI->GetMoveStatus() == EPathFollowingStatus::Idle)
		{
			if (Status.DestinationRemainingDistanceCm > 8.0f)
				Fail(TEXT("Fetch navigation stopped before reaching the placement stance"));
			else
			{
				Status.bDestinationReached = true;
				{
					// Return to the searched pickup's standing end pose. Freezing
					// the walk cycle here leaves the supporting foot in mid-air.
					FPoseSnapshot ArrivalPose;
					Mesh->SnapshotPose(ArrivalPose);
					Anim->RequestPoseBlendFromSnapshot(ArrivalPose, Spec.TransitionSeconds);
					Anim->SetAnimationAsset(Pickup, false, 1.0f);
					Anim->SetPlaying(false);
					Anim->SetPosition(Pickup->GetPlayLength(), false);
					Status.AnimationTimeSeconds = Pickup->GetPlayLength();
					Status.AnimationPlayRate = 0.f;
					Status.Phase = TEXT("settle");
					PhaseElapsed = 0.f;
					RefreshPose();
				}
			}
		}
	}
	else if (Status.Phase == TEXT("settle"))
	{
		RefreshPose();
		if (PhaseElapsed >= Spec.TransitionSeconds)
		{
			Status.Phase = Spec.bPlaceAfterHold ? TEXT("orient_place") : TEXT("hold");
			PhaseElapsed = 0.f;
		}
	}
	else if (Status.Phase == TEXT("orient_place"))
	{
		// The release stance was computed in the pickup-facing frame. Path
		// following changes actor yaw; restore that frame before sampling release.
		FRotator Rotation = GetOwner()->GetActorRotation();
		Rotation.Yaw = FMath::FixedTurn(Rotation.Yaw, Spec.FacingYaw,
			Spec.TurnRateDegreesPerSecond*DeltaTime);
		GetOwner()->SetActorRotation(Rotation);
		RefreshPose();
		if (FMath::Abs(FMath::FindDeltaAngleDegrees(Rotation.Yaw, Spec.FacingYaw)) < .1f)
			BeginPlace();
	}
	else if (Status.Phase == TEXT("place"))
	{
		const float Alpha = FMath::Clamp(PhaseElapsed/Spec.PlaceReleaseTime, 0.0f, 1.0f);
		FTransform AuthoredWrist;
		Sample(Place, WristBone, FMath::Min(PhaseElapsed, Place->GetPlayLength()), AuthoredWrist, Mesh);
		const FVector Effector = AuthoredWrist.GetLocation() + Mesh->GetComponentTransform().InverseTransformVectorNoScale(
			PlaceCorrection * FMath::SmoothStep(0.0f, 1.0f, Alpha));
		// Compute from the authored pose every tick, never from the previous IK
		// result. Only the selected arm adapts; pelvis and feet are not translated.
		// Fade the place IK in with the animation transition. Keep it active after
		// release so the arm does not snap back to the source pose mid-place.
		const float PlaceIKAlpha = FMath::SmoothStep(0.0f, 1.0f,
			FMath::Clamp(PhaseElapsed / FMath::Max(Spec.TransitionSeconds, 0.2f), 0.0f, 1.0f));
		Anim->SetInteractionTargets(Effector, Effector, FVector::ForwardVector, FVector::ForwardVector,
			FVector::UpVector, FVector::ForwardVector, FVector::ForwardVector,
			FVector::UpVector, FVector::UpVector, PlaceIKAlpha,
			0.0f, 1.0f, bAttached, 0.0f, 0.0f, false, true, true);
		Anim->SetPosition(FMath::Min(PhaseElapsed, Place->GetPlayLength()), false);
		RefreshPose();
		if (bAttached && PhaseElapsed >= Spec.PlaceReleaseTime) Release();
		if (PhaseElapsed >= Place->GetPlayLength())
		{
			Status.State = EHumanoidInteractionState::Stopped;
			Status.Phase = TEXT("complete");
			Status.bAnimationFinished = true;
			Status.bDestinationReached = Spec.bUseDestination;
			Restore();
		}
	}
	Status.bTargetSimulatingPhysics = Body && Body->IsSimulatingPhysics();
	if (Spec.bDrawDebug && GetWorld() && Mesh)
		DrawDebugLine(GetWorld(), Mesh->GetSocketLocation(WristBone), Target->GetActorLocation(), FColor::Green, false, 0, 0, 2);
}

bool UFetchInteractionLibrary::IsFetchAnimationCompatible(AActor* Humanoid, const FString& AnimationAsset)
{
	const auto* Mesh = IsValid(Humanoid) ? Humanoid->FindComponentByClass<USkeletalMeshComponent>() : nullptr;
	const auto* Clip = Load(AnimationAsset);
	return Mesh && Mesh->GetSkeletalMeshAsset() && Clip && Clip->GetSkeleton() &&
		Clip->GetSkeleton()->IsCompatibleMesh(Mesh->GetSkeletalMeshAsset(), true);
}

FPushApproachResult UFetchInteractionLibrary::ComputeFetchApproach(AActor* Humanoid, AActor* Target, const FFetchInteractionSpec& Spec)
{
	return UFetchInteractionComponent::ComputeApproach(Humanoid, Target, Spec);
}

FHumanoidInteractionStatus UFetchInteractionLibrary::StartFetch(AActor* Humanoid, AActor* Target, const FFetchInteractionSpec& Spec)
{
	if (!IsValid(Humanoid)) { FHumanoidInteractionStatus S; S.State = EHumanoidInteractionState::Failed; S.Error = TEXT("Invalid humanoid"); return S; }
	auto* Component = Humanoid->FindComponentByClass<UFetchInteractionComponent>();
	if (!Component) { Component = NewObject<UFetchInteractionComponent>(Humanoid); Component->RegisterComponent(); }
	Component->Start(Target, Spec);
	return Component->GetStatus();
}

FHumanoidInteractionStatus UFetchInteractionLibrary::StopFetch(AActor* Humanoid)
{
	if (IsValid(Humanoid)) if (auto* Component = Humanoid->FindComponentByClass<UFetchInteractionComponent>()) { Component->Stop(); return Component->GetStatus(); }
	return FHumanoidInteractionStatus();
}

FHumanoidInteractionStatus UFetchInteractionLibrary::GetFetchStatus(AActor* Humanoid)
{
	if (IsValid(Humanoid)) if (auto* Component = Humanoid->FindComponentByClass<UFetchInteractionComponent>()) return Component->GetStatus();
	return FHumanoidInteractionStatus();
}
