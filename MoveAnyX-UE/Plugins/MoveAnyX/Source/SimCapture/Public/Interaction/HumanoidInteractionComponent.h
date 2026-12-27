// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "HumanoidRig.h"
#include "HumanoidInteractionComponent.generated.h"

class AActor;
class USkeletalMeshComponent;
class UHumanoidInteractionAnimInstance;
class UAnimSequence;
class UPrimitiveComponent;
class USceneComponent;
class USphereComponent;
class UPhysicsAsset;
class UPhysicsConstraintComponent;

UENUM(BlueprintType)
enum class EHumanoidInteractionMode : uint8
{
	Animation,
	Physical,
};

UENUM(BlueprintType)
enum class EHumanoidInteractionState : uint8
{
	Idle,
	Approaching,
	Active,
	Stopping,
	Stopped,
	Failed,
	Settling,
};

/** Backend-neutral parameters for the first stationary push interaction. */
USTRUCT(BlueprintType)
struct SIMCAPTURE_API FPushInteractionSpec
{
	GENERATED_BODY()

	/** How the target follows the interaction after hand contact. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	EHumanoidInteractionMode Mode = EHumanoidInteractionMode::Animation;

	/** Retargeted animation on the humanoid's current skeleton. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FString AnimationAsset = TEXT("/Game/SMPL_ACTIONS/InteractionSMPLXHands/interaction_push_smplx_hands.interaction_push_smplx_hands");

	/** Non-looping transition played after the target drive stops. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FString StopAnimationAsset = TEXT("/Game/SMPL_ACTIONS/Sep13StrictInteraction/interaction_push_stop.interaction_push_stop");

	/** Desired gap between the estimated outer hand surface and the object. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float SurfaceClearanceCm = 0.0f;

	/** Fallback skin distance beyond finger joints when CPU skinned vertices are unavailable. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float HandSurfacePaddingCm = 2.75f;

	/** Blend weight for palm-to-surface and fingers-up wrist orientation. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PalmAlignmentAlpha = 1.0f;

	/**
	 * Contact height above the target collision-bounds bottom, in centimetres.
	 * A negative value keeps the authored/current hand height.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float ContactHeightCm = -1.0f;

	/** Reject targets that require an implausibly long shoulder-to-contact reach. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float MaxReachScale = 1.08f;

	/** Seconds used to blend the hands from the authored pose to the contact points. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float BlendInSeconds = 0.25f;

	/** World-space direction in which the humanoid applies the push force. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FVector PushDirection = FVector::ForwardVector;

	/** Distance from the target surface to the humanoid actor origin after navigation. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float StandOffCm = 35.0f;

	/** Rotate around Z toward the target once, without translating the actor. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bFaceTarget = true;

	/** Draw contact targets and arm segments for visual validation. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bDrawDebug = false;

	/** Optional bone parent in Animation mode. None attaches to the skeletal component. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FName AttachmentBone = NAME_None;

	/** Force applied at the hand contact midpoint each tick in Physical mode. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PhysicalForce = 500000.0f;

	/** Forward humanoid speed while the authored push animation is playing. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float InteractionSpeedCmPerSecond = 25.0f;

	/**
	 * Authored planar pelvis speed at animation rate 1. Zero measures it from
	 * the animation at runtime. Set this explicitly for a genuinely in-place clip.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float AnimationReferenceSpeedCmPerSecond = 0.0f;

	/** Bounds applied to the runtime stride-matching playback multiplier. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float MinAnimationPlayRate = 0.25f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float MaxAnimationPlayRate = 3.0f;

	/** Optional target mass override used only during Physical mode; zero preserves asset mass. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PhysicalMassKg = 0.0f;

	/** Stop automatically when the target actor reaches this world-space point. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bUseDestination = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FVector Destination = FVector::ZeroVector;

	/** Horizontal target-to-destination distance that counts as arrival. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float DestinationToleranceCm = 5.0f;
};

/** Pull uses the same contract as push with a pull-specific default animation. */
USTRUCT(BlueprintType)
struct SIMCAPTURE_API FPullInteractionSpec : public FPushInteractionSpec
{
	GENERATED_BODY()

	FPullInteractionSpec()
	{
		// Pull needs room between the target face and the character capsule so
		// the arms can extend and the retreating target clears the legs/feet.
		StandOffCm = 60.0f;

		// The strict September-13 asset preserves the original 34-frame,
		// 1.10-second backward pull cycle and its authored pelvis trajectory.
		// Later InteractionFinal/RootMotionFinal batches were padded to 8.3
		// seconds and hold the terminal pose for most of the clip.
		AnimationAsset = TEXT("/Game/SMPL_ACTIONS/Sep13StrictInteraction/interaction_pull.interaction_pull");
		StopAnimationAsset = TEXT("/Game/SMPL_ACTIONS/Sep13StrictInteraction/interaction_pull_stop.interaction_pull_stop");
	}
};

/** Stationary, task-space kick followed by a physical rigid-body impulse. */
USTRUCT(BlueprintType)
struct SIMCAPTURE_API FKickInteractionSpec
{
	GENERATED_BODY()

	/** Neutral full-body pose under the procedural leg solve. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FString AnimationAsset = TEXT("/Game/SMPL_ACTIONS/MotionLibrary/idle_neutral.idle_neutral");

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bRightFoot = true;

	/** Actor-origin distance from the contacted target face. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float StandOffCm = 48.0f;

	/** Contact height above the target bounds bottom; negative selects a low centre. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float ContactHeightCm = -1.0f;

	/** Clearance between the ankle target and the contacted face. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float FootSurfaceOffsetCm = 11.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float WindupDistanceCm = 18.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float WindupLiftCm = 13.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float WindupSeconds = 0.45f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float StrikeSeconds = 0.24f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float RecoverSeconds = 0.55f;

	/** Chaos impulse in kg*cm/s, applied at the visible foot contact point. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float ImpulseKgCmPerSecond = 4200.0f;

	/** Optional mass override during the kick; zero preserves the authored mass. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PhysicalMassKg = 12.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bFaceTarget = true;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bDrawDebug = false;
};

/** Single-arm boxing strike with a closed fist and a physical target impulse. */
USTRUCT(BlueprintType)
struct SIMCAPTURE_API FBoxingInteractionSpec
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	// Use the accepted Sep-13 retargeted neutral.  The old MotionLibrary
	// neutral was imported from the early Google pose and leaves the head and
	// thorax pitched forward during transient hand actions.
	FString AnimationAsset = TEXT("/Game/SMPL_ACTIONS/Sep13StrictInteraction/interaction_hold_idle.interaction_hold_idle");

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bRightHand = true;

	/** Actor-origin distance from the contacted target face. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float StandOffCm = 58.0f;

	/** Height above the target bounds bottom; negative selects chest height. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float ContactHeightCm = -1.0f;

	/** Wrist-to-fist distance retained behind the visible impact point. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float FistSurfaceOffsetCm = 9.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float WindupDistanceCm = 24.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float WindupSeconds = 0.34f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float StrikeSeconds = 0.18f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float RecoverSeconds = 0.46f;

	/** Chaos impulse in kg*cm/s, applied at the fist impact point. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float ImpulseKgCmPerSecond = 2600.0f;

	/** Optional mass override during the strike; zero preserves authored mass. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PhysicalMassKg = 0.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bFaceTarget = true;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bDrawDebug = false;
};

/** Reach, depress, hold, and release a WalkAnywhere task button. */
USTRUCT(BlueprintType)
struct SIMCAPTURE_API FPressButtonInteractionSpec
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	/** Catalog action or explicit path to a compatible base animation. */
	FString AnimationAsset = TEXT("press_button");

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bRightHand = true;

	/** Actor-origin distance from the unpressed button face. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	// This is the minimum distance.  When bAutoFitStandOff is enabled the
	// approach solver increases it to give the selected arm a natural extension.
	float StandOffCm = 35.0f;

	/** Fit the approach distance to the selected arm instead of using a fixed stance. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bAutoFitStandOff = true;

	/** Desired fraction of the shoulder-to-wrist chain used at contact. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PreferredArmExtension = 0.86f;

	/** Wrist-to-palm distance retained behind the visible button face. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PalmSurfaceOffsetCm = 3.0f;

	/** Distance from the wrist to the index-finger distal target. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float IndexFingerReachCm = 2.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float ReachSeconds = 1.40f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PressSeconds = 0.24f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float HoldSeconds = 0.18f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float RecoverSeconds = 1.20f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bFaceTarget = true;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bDrawDebug = false;
};

/** Which surface the two hands support during a carry interaction. */
UENUM(BlueprintType)
enum class ECarryHoldDirection : uint8
{
	Bottom UMETA(DisplayName = "Bottom"),
	Side UMETA(DisplayName = "Side")
};

/** Two-hand carry synthesized around object-relative grip points. */
USTRUCT(BlueprintType)
struct SIMCAPTURE_API FCarryInteractionSpec
{
	GENERATED_BODY()

	/** Animation attaches the prop; Physical keeps it as a Chaos rigid body. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	EHumanoidInteractionMode Mode = EHumanoidInteractionMode::Animation;

	/** Optional target mass override used only during Physical mode. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PhysicalMassKg = 8.0f;

	/** Small translational travel allowed at each wrist before the soft limit reacts. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Physical Grip")
	float PhysicalGripLinearLimitCm = 3.0f;

	/** Spring strength that pulls each object-side grip point back toward its wrist. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Physical Grip")
	float PhysicalGripStiffness = 180.0f;

	/** Velocity damping for each compliant wrist grip. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Physical Grip")
	float PhysicalGripDamping = 28.0f;

	/** Maximum force produced by one wrist grip, expressed in Newtons. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Physical Grip")
	float PhysicalGripMaxForceNewtons = 220.0f;

	/** Solver force at which either wrist grip breaks, expressed in Newtons. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Physical Grip")
	float PhysicalGripBreakForceNewtons = 320.0f;

	/** Fail-safe centre-to-guide error that releases both grips. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Physical Grip")
	float PhysicalGripBreakDistanceCm = 18.0f;

	/** Low two-hand pose used while reaching, lifting, and lowering. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FString PickupAnimationAsset = TEXT("/Game/SMPL_ACTIONS/Sep13StrictInteraction/interaction_hold_down.interaction_hold_down");

	/** The pickup asset is a full contact-to-upright lift, rather than a static low pose. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bPickupAnimationContainsLift = false;

	/** Stationary two-hand carrying pose. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FString IdleAnimationAsset = TEXT("/Game/SMPL_ACTIONS/Sep13StrictInteraction/interaction_hold_idle.interaction_hold_idle");

	/** Looping two-hand carrying locomotion pose. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FString WalkAnimationAsset = TEXT("/Game/SMPL_ACTIONS/Sep13StrictInteraction/interaction_hold_walk.interaction_hold_walk");

	/** A finite searched travel clip should hold its final pose instead of wrapping. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bLoopWalkAnimation = true;

	/** Independent authored placement phase; empty retains legacy reverse-pickup behavior. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FString PlaceAnimationAsset;

	/** Object surface supported by the hands. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	ECarryHoldDirection HoldDirection = ECarryHoldDirection::Bottom;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float StandOffCm = 45.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float SpeedCmPerSecond = 80.0f;

	/** Forward speed measured in the carry walk clip; zero keeps native timing. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float WalkAnimationReferenceSpeedCmPerSecond = 0.0f;

	/** Maximum yaw rotation rate while following a carry path. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float TurnRateDegreesPerSecond = 180.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float DestinationToleranceCm = 5.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bUseDestination = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FVector Destination = FVector::ZeroVector;

	/** Signed height of the carried object's origin relative to the humanoid actor origin. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float CarryHeightCm = 45.0f;

	/** Initial and pre-placement clearance above the supporting surface. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float LiftClearanceCm = 5.0f;

	/** Motion-to-task pickup height difference solved as a grounded knee bend. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PickupBodyLoweringCm = 0.0f;

	/** Height-adjustment time without a remaining pickup clip, including pre-placement. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float AdjustDurationSeconds = 0.6f;

	/** Forward distance from the humanoid actor origin to the carried object origin. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float CarryForwardCm = 42.0f;

	/** Scale authored pelvis vertical motion onto the carried object while walking. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float AnimationVerticalMotionScale = 1.0f;

	/** Scale authored pelvis lateral motion onto the carried object while walking. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float AnimationLateralMotionScale = 1.0f;

	/** Safety limits for animation-driven carry offsets. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float MaxAnimationVerticalOffsetCm = 8.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float MaxAnimationLateralOffsetCm = 6.0f;

	/** Fraction of object half-width used by bottom grips; side grips touch both faces. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float GripHalfWidthScale = 0.50f;

	/**
	 * Move both palm contacts from the object's centre of mass toward its
	 * humanoid-facing edge, as a fraction of half depth. Zero is the physically
	 * neutral default; positive values are an explicit authored-pose override.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float GripForwardScale = 0.0f;

	/** Side-grip height above Min.Z; zero uses SideGripHeightFraction. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float GripHeightFromBottomCm = 0.0f;

	/** Automatic side-grip height as a fraction of object height (0 = bottom). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float SideGripHeightFraction = 0.25f;

	/** Full 3D wrist-target tolerance for side grips; plane contact stays exact. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float SideContactToleranceCm = 22.0f;

	/**
	 * Distance from side-face palm contact to the controlled wrist joint.
	 * Zero preserves the legacy measured wrist-to-knuckle span. A positive
	 * value models palm thickness and keeps the visible hand on the box face.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float SidePalmThicknessCm = 0.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float ReachDurationSeconds = 0.6f;

	/** Blend from the currently visible locomotion pose into the carry pose. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float EntryBlendSeconds = 0.35f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float LiftDurationSeconds = 0.8f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float LowerDurationSeconds = 0.8f;

	/** Fade both hand constraints after placement instead of releasing in one frame. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float ReleaseDurationSeconds = 0.35f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float MaxReachScale = 1.25f;

	/** Hand-contact IK weight while carrying; one keeps both wrists on the object. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float CarryIKAlpha = 1.0f;

	/** Small residual correction retained when the authored wrists already match the grips. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float MinLiftIKAlpha = 0.08f;

	/** Mean wrist error at which lift correction reaches CarryIKAlpha. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float LiftIKFullErrorCm = 14.0f;

	/** Prevent low placements from reusing the extreme terminal pickup crouch. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float MaxPlacementCrouchAlpha = 0.70f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PalmAlignmentAlpha = 1.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bFaceTarget = true;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bDrawDebug = false;
};

/** Backend-facing result used to navigate to the force-opposing side first. */
USTRUCT(BlueprintType)
struct SIMCAPTURE_API FPushApproachResult
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly)
	bool bValid = false;

	UPROPERTY(BlueprintReadOnly)
	FVector Location = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly)
	FVector PushDirection = FVector::ForwardVector;

	UPROPERTY(BlueprintReadOnly)
	FString Error;

};

USTRUCT(BlueprintType)
struct SIMCAPTURE_API FHumanoidInteractionStatus
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly)
	EHumanoidInteractionState State = EHumanoidInteractionState::Idle;

	UPROPERTY(BlueprintReadOnly)
	FString Kind;

	/** Interaction-specific state such as reach, lift, carry, or lower. */
	UPROPERTY(BlueprintReadOnly)
	FString Phase;

	UPROPERTY(BlueprintReadOnly)
	FString TargetName;

	UPROPERTY(BlueprintReadOnly)
	FString Error;

	UPROPERTY(BlueprintReadOnly)
	EHumanoidInteractionMode Mode = EHumanoidInteractionMode::Animation;

	UPROPERTY(BlueprintReadOnly)
	float LeftHandErrorCm = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float RightHandErrorCm = 0.0f;

	/** Final anatomical arm telemetry after task-space IK and joint limiting. */
	UPROPERTY(BlueprintReadOnly)
	float LeftElbowInteriorAngleDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float RightElbowInteriorAngleDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float LeftShoulderIKSwingDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float RightShoulderIKSwingDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float LeftElbowIKSwingDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float RightElbowIKSwingDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float LeftElbowIKTwistDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float RightElbowIKTwistDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float LeftWristIKSwingDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float RightWristIKSwingDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float LeftWristIKTwistDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float RightWristIKTwistDegrees = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	bool bLeftArmJointLimitActive = false;

	UPROPERTY(BlueprintReadOnly)
	bool bRightArmJointLimitActive = false;

	/** Consecutive evaluated frames with the active door hand within contact tolerance. */
	UPROPERTY(BlueprintReadOnly)
	int32 ContactStableFrames = 0;

	/** Door interaction telemetry: lever depression and leaf swing in task space. */
	UPROPERTY(BlueprintReadOnly)
	float DoorHandlePressAlpha = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float DoorOpenAngleDegrees = 0.0f;

	/** Kick telemetry in task space. */
	UPROPERTY(BlueprintReadOnly)
	float KickFootErrorCm = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	FVector KickFootTargetWorld = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly)
	float KickTargetDisplacementCm = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float KickActorDriftCm = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	bool bKickImpulseApplied = false;

	/** Shared hand-action telemetry for boxing and button pressing. */
	UPROPERTY(BlueprintReadOnly)
	FVector ActionHandTargetWorld = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly)
	FVector ActionContactPointWorld = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly)
	float ActionTargetDisplacementCm = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	FVector ButtonHandContactWorld = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly)
	float ButtonPressAlpha = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	bool bActionTriggered = false;

	/** Current frame's world-space wrist IK targets. */
	UPROPERTY(BlueprintReadOnly)
	FVector LeftHandTargetWorld = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly)
	FVector RightHandTargetWorld = FVector::ZeroVector;

	/** Palm-surface points on the carried object, separate from wrist IK targets. */
	UPROPERTY(BlueprintReadOnly)
	FVector LeftPalmContactWorld = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly)
	FVector RightPalmContactWorld = FVector::ZeroVector;

	/** Positive distance from the object centre toward the humanoid-facing edge. */
	UPROPERTY(BlueprintReadOnly)
	float CarryContactDepthOffsetCm = 0.0f;

	/** Signed gap from the estimated left-hand mesh surface to the object. Negative means penetration. */
	UPROPERTY(BlueprintReadOnly)
	float LeftHandSurfaceClearanceCm = 0.0f;

	/** Signed gap from the estimated right-hand mesh surface to the object. Negative means penetration. */
	UPROPERTY(BlueprintReadOnly)
	float RightHandSurfaceClearanceCm = 0.0f;

	/** Wrist-to-leading-surface distance inferred from the current left-hand pose. */
	UPROPERTY(BlueprintReadOnly)
	float LeftHandForwardExtentCm = 0.0f;

	/** Wrist-to-leading-surface distance inferred from the current right-hand pose. */
	UPROPERTY(BlueprintReadOnly)
	float RightHandForwardExtentCm = 0.0f;

	/** True when contact uses current CPU-skinned hand vertices instead of bone padding. */
	UPROPERTY(BlueprintReadOnly)
	bool bUsingSkinnedHandSurface = false;

	UPROPERTY(BlueprintReadOnly)
	int32 LeftHandSurfaceVertexCount = 0;

	UPROPERTY(BlueprintReadOnly)
	int32 RightHandSurfaceVertexCount = 0;

	/** Angle between the left palm normal and the push direction. */
	UPROPERTY(BlueprintReadOnly)
	float LeftPalmAngleErrorDegrees = 180.0f;

	/** Angle between the right palm normal and the push direction. */
	UPROPERTY(BlueprintReadOnly)
	float RightPalmAngleErrorDegrees = 180.0f;

	/** Angle between the left wrist-to-knuckles direction and world up. */
	UPROPERTY(BlueprintReadOnly)
	float LeftFingerUpAngleErrorDegrees = 180.0f;

	/** Angle between the right wrist-to-knuckles direction and world up. */
	UPROPERTY(BlueprintReadOnly)
	float RightFingerUpAngleErrorDegrees = 180.0f;

	/** Requested object-relative contact height; negative means automatic. */
	UPROPERTY(BlueprintReadOnly)
	float RequestedContactHeightCm = -1.0f;

	/** Actual left contact height above the target collision-bounds bottom. */
	UPROPERTY(BlueprintReadOnly)
	float LeftContactHeightCm = 0.0f;

	/** Actual right contact height above the target collision-bounds bottom. */
	UPROPERTY(BlueprintReadOnly)
	float RightContactHeightCm = 0.0f;

	/** Geometry-derived grasp amount: zero for a plane, one for a narrow bar. */
	UPROPERTY(BlueprintReadOnly)
	float LeftGripCurlAlpha = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float RightGripCurlAlpha = 0.0f;

	/** Partial crouch amount selected from the live object/hand geometry. */
	UPROPERTY(BlueprintReadOnly)
	float CarryPostureAlpha = 0.0f;

	/** Evaluated grounded pelvis translation, in mesh component centimetres. */
	UPROPERTY(BlueprintReadOnly)
	FVector CarryBodyOffsetCm = FVector::ZeroVector;

	/** Finger tangent error against the saved object-local grip, not world up. */
	UPROPERTY(BlueprintReadOnly, Category="Interaction")
	float LeftCarryFingerAngleErrorDegrees = 180.0f;

	UPROPERTY(BlueprintReadOnly, Category="Interaction")
	float RightCarryFingerAngleErrorDegrees = 180.0f;

	UPROPERTY(BlueprintReadOnly)
	FVector CarryPelvisWorld = FVector::ZeroVector;
	UPROPERTY(BlueprintReadOnly)
	FVector CarryLeftFootWorld = FVector::ZeroVector;
	UPROPERTY(BlueprintReadOnly)
	FVector CarryRightFootWorld = FVector::ZeroVector;

	/** Contacts were verified against the target collision surface and frozen locally. */
	UPROPERTY(BlueprintReadOnly)
	bool bCarrySurfaceContactsValid = false;
	/** Closest central-palm skin distance to the bottom support plane (cm). */
	UPROPERTY(BlueprintReadOnly)
	float LeftCarryPalmSurfaceClearanceCm = 0.0f;
	UPROPERTY(BlueprintReadOnly)
	float RightCarryPalmSurfaceClearanceCm = 0.0f;
	/** Worst middle/distal finger-pad gap to the bottom plane, including thumb. */
	UPROPERTY(BlueprintReadOnly)
	float LeftCarryFingerPadMaxGapCm = 0.0f;
	UPROPERTY(BlueprintReadOnly)
	float RightCarryFingerPadMaxGapCm = 0.0f;


	/** Mean wrist height before contact IK, used by height-driven carry reach. */
	UPROPERTY(BlueprintReadOnly)
	float CarryWristHeightCm = 0.0f;

	/** Current lower surface height of the carried object. */
	UPROPERTY(BlueprintReadOnly)
	float CarryTargetBottomZCm = 0.0f;

	/** True once further crouching is unnecessary for the fixed arm bend. */
	UPROPERTY(BlueprintReadOnly)
	bool bCarryPostureHeightResolved = false;

	/** True only while Animation mode owns the target through attachment. */
	UPROPERTY(BlueprintReadOnly)
	bool bTargetAttached = false;

	/** True while the target is being simulated as a rigid body. */
	UPROPERTY(BlueprintReadOnly)
	bool bTargetSimulatingPhysics = false;

	/** True while both compliant physical carry grips are intact. */
	UPROPERTY(BlueprintReadOnly)
	bool bPhysicalGripActive = false;

	/** Latched when either native joint or the distance fail-safe releases the load. */
	UPROPERTY(BlueprintReadOnly)
	bool bPhysicalGripBroken = false;

	/** Sum of the latest forces reported by the two wrist constraints, in Newtons. */
	UPROPERTY(BlueprintReadOnly)
	float PhysicalGripForceNewtons = 0.0f;

	/** Distance between the simulated object centre and its kinematic guide. */
	UPROPERTY(BlueprintReadOnly)
	float PhysicalGripGuideErrorCm = 0.0f;

	/** Current target rigid-body linear speed, in centimetres per second. */
	UPROPERTY(BlueprintReadOnly)
	float TargetSpeedCmPerSecond = 0.0f;

	/** Actual humanoid planar speed produced by the push driver. */
	UPROPERTY(BlueprintReadOnly)
	float HumanoidSpeedCmPerSecond = 0.0f;

	/** Authored animation travel speed used as the stride-matching denominator. */
	UPROPERTY(BlueprintReadOnly)
	float AnimationReferenceSpeedCmPerSecond = 0.0f;

	/** Spatial scale applied to every authored root-motion delta. */
	UPROPERTY(BlueprintReadOnly)
	float RootMotionScale = 0.0f;

	/** Playback remains at one so authored acceleration and timing are preserved. */
	UPROPERTY(BlueprintReadOnly)
	float AnimationPlayRate = 1.0f;

	/** Current source-sequence position before the fixed playback multiplier. */
	UPROPERTY(BlueprintReadOnly)
	float AnimationTimeSeconds = 0.0f;

	/** Current normalized source-sequence position, from zero through one. */
	UPROPERTY(BlueprintReadOnly)
	float AnimationPhase = 0.0f;

	/** Authored forward speed at the current source-sequence phase. */
	UPROPERTY(BlueprintReadOnly)
	float AuthoredPhaseSpeedCmPerSecond = 0.0f;

	/** Current world-space push command derived from the authored phase profile. */
	UPROPERTY(BlueprintReadOnly)
	float RequestedProfileSpeedCmPerSecond = 0.0f;

	/** Total forward movement commanded by the profile since push activation. */
	UPROPERTY(BlueprintReadOnly)
	float RequestedTravelCm = 0.0f;

	/** Total forward humanoid movement actually accepted by the swept actor move. */
	UPROPERTY(BlueprintReadOnly)
	float ActualTravelCm = 0.0f;

	/** True when this frame's swept actor movement was reduced by collision. */
	UPROPERTY(BlueprintReadOnly)
	bool bMovementBlocked = false;

	/** True after the non-looping authored push sequence has supplied its final delta. */
	UPROPERTY(BlueprintReadOnly)
	bool bAnimationFinished = false;

	UPROPERTY(BlueprintReadOnly)
	bool bUseDestination = false;

	UPROPERTY(BlueprintReadOnly)
	FVector Destination = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly)
	float DestinationRemainingDistanceCm = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	bool bDestinationReached = false;
};

/**
 * Runtime solver for humanoid-object interactions. Interaction-specific setup is
 * kept here while animation scheduling remains in UAnimActionComponent.
 */
UCLASS(ClassGroup = (Sim), meta = (BlueprintSpawnableComponent))
class SIMCAPTURE_API UHumanoidInteractionComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UHumanoidInteractionComponent();

	bool PreparePush(AActor* InTarget, const FPushInteractionSpec& InSpec,
		const FVector& InApproachLocation, float InAcceptanceRadiusCm);
	bool StartPush(AActor* InTarget, const FPushInteractionSpec& InSpec);
	bool PreparePull(AActor* InTarget, const FPullInteractionSpec& InSpec,
		const FVector& InApproachLocation, float InAcceptanceRadiusCm);
	bool StartPull(AActor* InTarget, const FPullInteractionSpec& InSpec);
	bool PrepareCarry(AActor* InTarget, const FCarryInteractionSpec& InSpec,
		const FVector& InApproachLocation, float InAcceptanceRadiusCm);
	bool StartCarry(AActor* InTarget, const FCarryInteractionSpec& InSpec);
	bool PrepareKick(AActor* InTarget, const FKickInteractionSpec& InSpec,
		const FVector& InApproachLocation, float InAcceptanceRadiusCm);
	bool StartKick(AActor* InTarget, const FKickInteractionSpec& InSpec);
	bool PrepareBoxing(AActor* InTarget, const FBoxingInteractionSpec& InSpec,
		const FVector& InApproachLocation, float InAcceptanceRadiusCm);
	bool StartBoxing(AActor* InTarget, const FBoxingInteractionSpec& InSpec);
	bool PreparePressButton(AActor* InTarget, const FPressButtonInteractionSpec& InSpec,
		const FVector& InApproachLocation, float InAcceptanceRadiusCm);
	bool StartPressButton(AActor* InTarget, const FPressButtonInteractionSpec& InSpec);
	/** Reach and operate a hinged door with the anatomically appropriate arm. */
	bool StartDoorHandleReach(AActor* Door, bool bBackSide, bool bPullDoor = false,
		bool bCloseDoor = false,
		bool bUseHandle = true,
		float OpenAngleDegrees = 95.0f,
		float StanceNormalDistanceCm = 35.0f);
	void StopInteraction(bool bPlayStopAnimation = true);
	FHumanoidInteractionStatus GetStatus() const;
	UClass* GetPreCarryAnimClass() const { return PreCarryAnimClass; }
	uint8 GetPreCarryAnimationMode() const { return PreCarryAnimationMode; }

	virtual void TickComponent(float DeltaTime, ELevelTick TickType,
		FActorComponentTickFunction* ThisTickFunction) override;

private:
	USkeletalMeshComponent* GetMesh() const;
	bool ValidateArm(const FName Shoulder, const FName Elbow, const FName Wrist, FString& OutError) const;
	void ResolveInteractionRig();
	bool FindSurfaceContact(const FVector& QueryWorld, FVector& OutPoint,
		FVector& OutNormal, float* OutGripCurlAlpha = nullptr,
		const FVector* ShoulderWorld = nullptr, bool bLeftHand = false) const;
	bool BuildHandVertexCache();
	bool BuildHandReferenceFrame(const FName Wrist, bool bLeftHand,
		FVector& OutFingerAxisInWrist, FVector& OutPalmAxisInWrist,
		const UAnimSequence* Sequence = nullptr) const;
	void RefreshSkinnedVertexPositions();
	float MeasureHandForwardExtent(FName Wrist, const FVector& SurfaceNormal, FVector& OutLeadingWorld) const;
	bool MeasureHandOrientation(const FName Wrist, bool bLeftHand,
		const FVector& DesiredPalmWorld, float& OutPalmAngleDegrees,
		float& OutFingerUpAngleDegrees) const;
	bool ComputeArmTarget(const FName Shoulder, const FName Elbow, const FName Wrist,
		FVector& OutTargetComponent, float& OutErrorCm,
		float& OutSurfaceClearanceCm, float& OutForwardExtentCm,
		FVector& OutPalmDirectionComponent, float& OutContactHeightCm,
		float& OutGripCurlAlpha, float& OutAcquisitionErrorCm);
	void Fail(const FString& Error);
	bool ConfigurePhysicalMode();
	bool ConstrainPhysicalPullGrip(const FVector& LeftPoint, const FVector& RightPoint);
	bool ConstrainPhysicalCarryGrip(const FVector& LeftPoint, const FVector& RightPoint);
	bool AttachAnimationTarget();
	void ReleasePhysicalContact();
	void RestoreInteractionMode();
	void UpdateTargetRuntimeStatus();
	bool PrepareLinearInteraction(AActor* InTarget, const FPushInteractionSpec& InSpec,
		const FVector& InApproachLocation, float InAcceptanceRadiusCm, bool bInPull);
	void IgnoreApproachTargetPawnCollision();
	void RestoreApproachTargetPawnCollision();
	bool StartLinearInteraction(AActor* InTarget, const FPushInteractionSpec& InSpec,
		bool bInPull);
	bool UpdateDestinationStatus();
	bool StartCarryInternal(AActor* InTarget, const FCarryInteractionSpec& InSpec);
	bool StartKickInternal(AActor* InTarget, const FKickInteractionSpec& InSpec);
	bool ConfigureKickPhysics();
	void TickKick(float DeltaTime);
	bool StartBoxingInternal(AActor* InTarget, const FBoxingInteractionSpec& InSpec);
	bool ConfigureBoxingPhysics();
	void TickBoxing(float DeltaTime);
	bool StartPressButtonInternal(AActor* InTarget,
		const FPressButtonInteractionSpec& InSpec);
	void TickPressButton(float DeltaTime);
	bool InitializeSingleHandAction(const FString& AnimationAsset, bool bRightHand,
		float BlendSeconds, FString& OutError);
	void DriveSingleHandTarget(bool bRightHand, const FVector& WristTargetWorld,
		const FVector& PalmDirectionWorld, float IKAlpha, float CurlAlpha,
		const FVector& IndexFingerTargetWorld = FVector::ZeroVector,
		float IndexFingerIKAlpha = 0.0f);
	void TickDoorHandleReach(float DeltaTime);
	void BeginDoorBodyFollow(const FVector& InitialContactWorld);
	void TickDoorBodyFollow(const FVector& ContactWorld, float DeltaTime);
	void EndDoorBodyFollow();
	void TickCarry(float DeltaTime);
	bool LoadCarryAnimation(const FString& AssetPath, bool bLooping);
	/** Capture the currently visible mesh pose before changing carry clips. */
	void RequestCarryPoseBlend(float DurationSeconds);
	void UpdateCarryGroundAlignment(float DeltaTime, bool bSnap,
		bool bCalibrateContactHeight = false);
	bool ComputeCarryHandTargets(FVector& OutLeftTarget, FVector& OutRightTarget,
		FVector& OutLeftPalm, FVector& OutRightPalm, FVector& OutLeftFinger, FVector& OutRightFinger);
	FVector GetCarryAnchorLocation() const;
	FVector GetCarryHoldForward() const;
	FVector GetCarryTravelAnchorLocation() const;
	bool IsCarryObjectPathClear(const FVector& From, const FVector& To) const;
	bool IsCarryObjectTurnClear(const FTransform& From, const FTransform& To) const;
	void BeginCarryTravel();
	void TickCarryGlobalTravel(float DeltaTime);
	bool StartCarryGlobalMove();
	void StopCarryGlobalMove();
	FVector GetAuthoredCarryObjectLocation() const;
	void BeginCarryLowering();
	void FinishCarry();
	bool ConfigureCarryTarget();
	bool IsPhysicalCarry() const;
	FTransform GetCarryGuideTransform() const;
	FVector GetCarryGuideLocation() const;
	void SetCarryGuideLocation(const FVector& Location);
	void SetCarryGuideRotation(const FRotator& Rotation);
	void ApplyPhysicalCarryTranslationDrive();
	void ApplyPhysicalCarryOrientationDrive();
	bool UpdatePhysicalCarryGripStatus();
	void BreakPhysicalCarryGrip(const FString& Reason);

	struct FPushMotionProfile
	{
		float DurationSeconds = 0.0f;
		FVector AuthoredDirection = FVector::ForwardVector;
		TArray<float> SampleTimes;
		TArray<float> CumulativeTravelCm;
		float TotalTravelCm = 0.0f;
		float ReferenceSpeedCmPerSecond = 0.0f;

		bool IsValid() const;
		float DistanceAtTime(float TimeSeconds) const;
		float VelocityAtTime(float TimeSeconds) const;
	};

	bool BuildPushMotionProfile(const class UAnimSequence* Sequence,
		FPushMotionProfile& OutProfile) const;
	float GetPushAnimationTimeSeconds() const;
	void FinishAuthoredPush();
	bool BeginStopAnimation();
	void FinalizeStopAnimation();

	struct FPrimitivePhysicsState
	{
		TWeakObjectPtr<UPrimitiveComponent> Primitive;
		ECollisionEnabled::Type CollisionEnabled = ECollisionEnabled::NoCollision;
		FCollisionResponseContainer Responses;
		ECollisionChannel ObjectType = ECC_WorldDynamic;
		TWeakObjectPtr<USceneComponent> Parent;
		FName Socket = NAME_None;
		FTransform RelativeTransform = FTransform::Identity;
		bool bWeldedForInteraction = false;
		bool bSimulatePhysics = false;
		float MassKg = 0.0f;
		bool bMassOverride = false;
		bool bCanEverAffectNavigation = false;
		uint8 DOFMode = 0;
	};

	UPROPERTY()
	TObjectPtr<AActor> Target;

	UPROPERTY()
	TObjectPtr<UHumanoidInteractionAnimInstance> InteractionAnimInstance;

	UPROPERTY()
	TObjectPtr<UAnimSequence> StopAnimationSequence;

	FPushInteractionSpec PushSpec;
	FCarryInteractionSpec CarrySpec;
	FKickInteractionSpec KickSpec;
	FBoxingInteractionSpec BoxingSpec;
	FPressButtonInteractionSpec PressButtonSpec;
	FHumanoidInteractionStatus Status;
	FName LeftShoulder = TEXT("left_shoulder");
	FName LeftElbow = TEXT("left_elbow");
	FName LeftWrist = TEXT("left_wrist");
	FName RightShoulder = TEXT("right_shoulder");
	FName RightElbow = TEXT("right_elbow");
	FName RightWrist = TEXT("right_wrist");
	FName LeftFoot = TEXT("left_foot");
	FName RightFoot = TEXT("right_foot");
	FName LeftAnkle = TEXT("left_ankle");
	FName RightAnkle = TEXT("right_ankle");
	TArray<FName> LeftHandContactBones = {
		TEXT("left_thumb1"), TEXT("left_thumb2"), TEXT("left_thumb3"),
		TEXT("left_index1"), TEXT("left_index2"), TEXT("left_index3"),
		TEXT("left_middle1"), TEXT("left_middle2"), TEXT("left_middle3"),
		TEXT("left_ring1"), TEXT("left_ring2"), TEXT("left_ring3"),
		TEXT("left_pinky1"), TEXT("left_pinky2"), TEXT("left_pinky3")};
	TArray<FName> RightHandContactBones = {
		TEXT("right_thumb1"), TEXT("right_thumb2"), TEXT("right_thumb3"),
		TEXT("right_index1"), TEXT("right_index2"), TEXT("right_index3"),
		TEXT("right_middle1"), TEXT("right_middle2"), TEXT("right_middle3"),
		TEXT("right_ring1"), TEXT("right_ring2"), TEXT("right_ring3"),
		TEXT("right_pinky1"), TEXT("right_pinky2"), TEXT("right_pinky3")};
	FVector ActorAnchor = FVector::ZeroVector;
	float PullApproachNoProgressSeconds = 0.f;
	FVector PullApproachProgressLocation = FVector::ZeroVector;
	FVector ApproachLocation = FVector::ZeroVector;
	FVector LeftPullGripLocalPoint = FVector::ZeroVector;
	FVector RightPullGripLocalPoint = FVector::ZeroVector;
	FVector LeftPullGripLocalNormal = FVector::ZeroVector;
	FVector RightPullGripLocalNormal = FVector::ZeroVector;
	float LeftPullGripCurl = 0.0f;
	float RightPullGripCurl = 0.0f;
	bool bLeftPullGripAnchored = false;
	bool bRightPullGripAnchored = false;
	FVector InitialMeshRelativeLocation = FVector::ZeroVector;
	UPROPERTY(Transient)
	TObjectPtr<UClass> PreCarryAnimClass;
	uint8 PreCarryAnimationMode = 0;
	FRotator InitialMeshRelativeRotation = FRotator::ZeroRotator;
	FRotator InitialActorRotation = FRotator::ZeroRotator;
	FRotator TargetActorRotation = FRotator::ZeroRotator;
	FVector PoseOriginCompensation = FVector::ZeroVector;
	float PoseYawCompensation = 0.0f;
	float ApproachAcceptanceRadiusCm = 8.0f;
	float ElapsedSeconds = 0.0f;
	float SettlingElapsedSeconds = 0.0f;
	float PreviousProfileDistanceCm = 0.0f;
	float PreviousAnimationTimeSeconds = 0.0f;
	float StopAnimationDurationSeconds = 0.0f;
	FPushMotionProfile PushMotionProfile;
	TArray<int32> LeftHandVertexIndices;
	TArray<int32> RightHandVertexIndices;
	TArray<FVector3f> SkinnedVertexPositions;
	FVector LeftFingerAxisInWrist = FVector::ZeroVector;
	FVector RightFingerAxisInWrist = FVector::ZeroVector;
	FVector LeftPalmAxisInWrist = FVector::ZeroVector;
	FVector RightPalmAxisInWrist = FVector::ZeroVector;
	bool bModeActivated = false;
	bool bAuthoredPushFinished = false;
	bool bPhysicalSettling = false;
	bool bPullInteraction = false;
	bool bCarryInteraction = false;
	bool bDoorHandleReach = false;
	bool bKickInteraction = false;
	bool bBoxingInteraction = false;
	bool bPressButtonInteraction = false;
	/** Smooth final yaw alignment before replacing locomotion with the button pose. */
	bool bPressButtonApproachAlignmentActive = false;
	float PressButtonApproachAlignmentElapsedSeconds = 0.0f;
	float PressButtonApproachAlignmentDurationSeconds = 0.0f;
	FRotator PressButtonApproachStartRotation = FRotator::ZeroRotator;
	FRotator PressButtonApproachTargetRotation = FRotator::ZeroRotator;
	bool bDoorHandleBackSide = false;
	bool bDoorPull = false;
	bool bDoorClosing = false;
	bool bDoorUseHandle = true;
	bool bDoorRightHand = true;
	enum class EDoorInteractionPhase : uint8 { None, Align, Reach, Press, Push, Open };
	EDoorInteractionPhase DoorInteractionPhase = EDoorInteractionPhase::None;
	float DoorPhaseElapsedSeconds = 0.0f;
	float DoorTargetOpenAngleDegrees = 95.0f;
	float DoorInitialOpenAngleDegrees = 0.0f;
	FVector DoorAlignmentStartActorLocation = FVector::ZeroVector;
	FVector DoorAlignmentTargetActorLocation = FVector::ZeroVector;
	FRotator DoorAlignmentStartActorRotation = FRotator::ZeroRotator;
	FRotator DoorAlignmentTargetActorRotation = FRotator::ZeroRotator;
	/** Authored body action played while the leaf is being driven. */
	FString DoorSwingAnimationAsset;
	/** Source-action timing used to keep reach, contact, swing and release continuous. */
	float DoorActionReachStartSeconds = 0.0f;
	float DoorActionContactSeconds = 0.0f;
	float DoorActionSwingStartSeconds = 0.0f;
	float DoorActionReleaseSeconds = 0.0f;
	float DoorActionEndSeconds = 0.0f;
	float DoorActionCurrentSeconds = 0.0f;
	/** True once the single continuous door action has been loaded. */
	bool bDoorSwingAnimationStarted = false;
	/** Pull releases the lever at the authored release event, with a short IK fade. */
	bool bDoorHandleReleased = false;
	/** Rest wrist for the non-contact arm during a one-armed door push. */
	FVector DoorPassiveWristTargetWorld = FVector::ZeroVector;
	/** Filtered wrist-to-knuckle vector used during the Reach transition. */
	FVector DoorReachWristToKnucklesWorld = FVector::ZeroVector;
	bool bDoorReachWristOffsetValid = false;
	FVector DoorHandleReferenceOffsetWorld = FVector::ZeroVector;
	/** Mechanical lever direction at the accepted contact frame. */
	FVector DoorHandleReferenceFingerDirectionWorld = FVector::UpVector;
	/** Authored hand frame at accepted contact, transported with the moving leaf. */
	FVector DoorHandleReferenceAuthoredFingerWorld = FVector::UpVector;
	FVector DoorHandleReferenceAuthoredPalmWorld = FVector::ForwardVector;
	FQuat DoorHandleReferenceLeafRotationWorld = FQuat::Identity;
	bool bDoorHandleReferenceCaptured = false;
	/** Pull-only mesh-space grounding applied while the continuous door action blends in. */
	float DoorGroundAlignmentOffsetCm = 0.0f;
	/** Base mesh origin of the current door clip after V2 static-pelvis calibration. */
	FVector DoorActionMeshRelativeLocation = FVector::ZeroVector;
	/** Loaded V2 source used to turn its root trajectory into swept capsule motion. */
	TObjectPtr<UAnimSequence> DoorActionSequence;
	/** Root at the first panel-motion source frame, in mesh component space. */
	FName DoorMotionRoot;
	TArray<FName> DoorKnuckles;
	FVector DoorPalmCenterLocal = FVector::ZeroVector;
	FTransform DoorActionRootAtSwingStart = FTransform::Identity;
	/** Current V2 root displacement mapped to world space; horizontal only. */
	FVector DoorActionAuthoredRootDeltaWorld = FVector::ZeroVector;
	/** Root displacement at the authored pull-release event.  The post-release
	 * V2 step is expressed relative to this point so it can continue without
	 * pulling the capsule back toward the moving handle. */
	FVector DoorActionAuthoredRootAtReleaseDeltaWorld = FVector::ZeroVector;
	/** CharacterMovement-driven step that keeps the shoulder in range of the moving handle. */
	bool bDoorBodyFollowActive = false;
	FVector DoorBodyFollowStartActorLocation = FVector::ZeroVector;
	FVector DoorBodyFollowInitialContactWorld = FVector::ZeroVector;
	/** Safe actor stance captured when a pull releases the moving handle. */
	FVector DoorBodyFollowReleaseActorLocation = FVector::ZeroVector;
	bool bDoorBodyFollowReleaseLocationCaptured = false;
	FVector DoorBodyFollowNormalWorld = FVector::ForwardVector;
	/** Persistent swept correction accumulated when the candidate leaf would reach a visible bone. */
	FVector DoorBodyFollowSafetyOffsetWorld = FVector::ZeroVector;
	float DoorSavedMaxWalkSpeed = 0.0f;
	float DoorSavedMaxAcceleration = 0.0f;
	bool bDoorSavedRunPhysicsWithNoController = false;
	bool bDoorSavedOrientRotationToMovement = false;
	bool bDoorSavedUseControllerRotationYaw = false;
	enum class EKickPhase : uint8 { None, Windup, Strike, Recover };
	EKickPhase KickPhase = EKickPhase::None;
	float KickPhaseElapsedSeconds = 0.0f;
	FVector KickStartActorLocation = FVector::ZeroVector;
	FVector KickStartFootWorld = FVector::ZeroVector;
	FVector KickStartSupportFootWorld = FVector::ZeroVector;
	FVector KickSupportKneePoleWorld = FVector::ZeroVector;
	FVector KickWindupFootWorld = FVector::ZeroVector;
	FVector KickContactFootWorld = FVector::ZeroVector;
	FVector KickContactPointWorld = FVector::ZeroVector;
	FVector KickDirectionWorld = FVector::ForwardVector;
	FVector KickInitialTargetLocation = FVector::ZeroVector;
	TWeakObjectPtr<UPrimitiveComponent> KickPhysicsRoot;
	bool bKickImpulseApplied = false;
	enum class EBoxingPhase : uint8 { None, Windup, Strike, Recover };
	EBoxingPhase BoxingPhase = EBoxingPhase::None;
	float BoxingPhaseElapsedSeconds = 0.0f;
	FVector HandActionStartActorLocation = FVector::ZeroVector;
	FVector HandActionStartWristWorld = FVector::ZeroVector;
	FVector HandActionStartFingerWorld = FVector::ZeroVector;
	FVector HandActionWindupWristWorld = FVector::ZeroVector;
	FVector HandActionContactWristWorld = FVector::ZeroVector;
	FVector HandActionContactPointWorld = FVector::ZeroVector;
	HumanoidRig::FPressContact ButtonContact;
	FVector HandActionDirectionWorld = FVector::ForwardVector;
	FVector HandActionInitialTargetLocation = FVector::ZeroVector;
	TWeakObjectPtr<UPrimitiveComponent> BoxingPhysicsRoot;
	bool bBoxingImpulseApplied = false;
	enum class EPressButtonPhase : uint8 { None, Reach, Press, Hold, Recover };
	EPressButtonPhase PressButtonPhase = EPressButtonPhase::None;
	float PressButtonPhaseElapsedSeconds = 0.0f;
	/** Entry cross-fade duration copied from the humanoid animation configuration. */
	float PressButtonTransitionSeconds = 0.0f;
	float PressButtonPressProgress = 0.0f;
	FVector ButtonPressedWristWorld = FVector::ZeroVector;
	enum class ECarryPhase : uint8 {
		None, Reach, Lift, AdjustPickup, Hold, Travel, SettleFeet,
		Lower, Release
	};
	ECarryPhase CarryPhase = ECarryPhase::None;
	FTransform CarryInitialTargetTransform = FTransform::Identity;
	FTransform CarryLowerStartTransform = FTransform::Identity;
	/** Kinematic task-space target. Physical carry moves the wrists toward it,
	 * while Chaos alone determines the actual prop transform. */
	FTransform CarryGuideTransform = FTransform::Identity;
	FQuat CarryGuideRotationInOwnerSpace = FQuat::Identity;
	FVector CarryObjectLocalBoundsCenter = FVector::ZeroVector;
	FVector CarryObjectLocalBoundsExtent = FVector::ZeroVector;
	FVector CarryDropLocation = FVector::ZeroVector;
	FVector CarryAdjustmentStartLocation = FVector::ZeroVector;
	FVector CarryAdjustmentGoalLocation = FVector::ZeroVector;
	FVector CarryNavigationGoal = FVector::ZeroVector;
	/** Collision-clear final stance; may lie just beyond the conservatively eroded NavMesh. */
	FVector CarryPhysicalPlacementGoal = FVector::ZeroVector;
	TArray<FVector> CarryNavigationPathPoints;
	FVector CarryNavigationPreviousActorLocation = FVector::ZeroVector;
	FVector CarryNavigationObjectOffset = FVector::ZeroVector;
	float CarryNavigationLiftStartZ = 0.0f;
	float CarryNavigationLiftElapsedSeconds = 0.0f;
	float CarryNavigationPlacementLiftStartZ = 0.0f;
	float CarryNavigationPlacementLiftElapsedSeconds = 0.0f;
	bool bCarryNavigationMoveRequested = false;
	bool bCarryPlacementStanceAdjusting = false;
	bool bCarryNavigationLiftPending = false;
	bool bCarryNavigationLiftActive = false;
	bool bCarryNavigationPlacementLiftActive = false;
	bool bCarryTravelPendingAnimationReset = false;
	/** Defer G1's walk asset swap until the first dedicated travel tick. */
	bool bCarryTravelAnimationSwitchPending = false;
	bool bCarryWalkNeedsLoopBlend = false;
	/** A non-periodic mocap carry clip is cross-faded across each loop wrap. */
	bool bCarryLoopBlendArmed = false;
	float CarryPreviousAnimationTimeSeconds = 0.0f;
	bool bCarryPostRoutePoseSettle = false;
	float CarryTravelHeightOverrideZ = -TNumericLimits<float>::Max();
	// Stable task-space forward selected from the character-to-object grip.
	// Carry anchoring must not drift when an authored animation changes the
	// visible root orientation.
	FVector CarryTaskForward = FVector::ForwardVector;
	float CarryPhaseElapsedSeconds = 0.0f;
	float CarryReachPostureAlpha = 0.0f;
	float CarryApproachNoProgressSeconds = 0.0f;
	float CarryApproachLastDistance = TNumericLimits<float>::Max();
	FVector CarryApproachProgressLocation = FVector(TNumericLimits<float>::Max());
	float CarryContactLossSeconds = 0.0f;
	bool bCarrySurfaceContactsValid = false;
	FVector CarrySurfaceLocalPoints[2];
	FVector CarrySurfaceLocalNormals[2];
	FVector CarrySurfaceLocalFingers[2];
	float CarryPlacementStartActorYaw = 0.0f;

	float CarryEntryTransitionRemainingSeconds = 0.0f;
	/** Clip cross-fade duration inherited from the humanoid animation component. */
	float CarryTransitionDurationSeconds = 0.0f;
	float CarryEntryStartActorYawDegrees = 0.0f;
	float CarryPlacementPostureTargetAlpha = 0.0f;
	float CarryPlacementProgressAlpha = 0.0f;
	/** Blend from the crouched pickup pose (0) to the authored upright carry pose (1). */
	float CarryTravelWalkBlendAlpha = 1.0f;
	float CarryLiftClipFraction = 1.0f;
	float CarryReachContactElapsedSeconds = 0.0f;
	int32 CarryReachPoseEvaluationFrames = 0;
	int32 CarryStableContactFrames = 0;
	float CarryReferenceLeftArmSpanCm = 0.0f;
	float CarryReferenceRightArmSpanCm = 0.0f;
	float CarryLeftPalmCenterOffsetCm = 0.0f;
	float CarryRightPalmCenterOffsetCm = 0.0f;
	float CarryResolvedSideGripHeightCm = -1.0f;
	FVector CarryPlacementSettleTargetLocation = FVector::ZeroVector;
	bool bCarryDirectVerticalPlacement = false;
	float CarryPlacementBodyLoweringCm = 0.0f;
	float CarryPlacementBodyLoweringAlpha = 0.0f;
	float CarryPlacementBodyLoweringTargetCm = 0.0f;
	bool bCarryPlacementUsesPickupPose = false;
	// The contact points are fixed on the prop once both hands acquire it.
	// Recomputing them from its world AABB makes them slide during yaw turns.
	FVector CarryLeftGripLocalPoint = FVector::ZeroVector;
	FVector CarryRightGripLocalPoint = FVector::ZeroVector;
	FVector CarryLeftContactLocalPoint = FVector::ZeroVector;
	FVector CarryRightContactLocalPoint = FVector::ZeroVector;
	bool bCarryGripLocalAnchorsValid = false;
	float CarryGroundAlignmentOffsetCm = 0.0f;
	float CarryGroundContactHeightCm = 1.5f;
	bool bCarryGroundContactHeightInitialized = false;
	FVector CarryObjectShoulderOffset = FVector::ZeroVector;
	bool bCarryObjectShoulderOffsetInitialized = false;
	FVector CarryTravelStartMeshRelativeLocation = FVector::ZeroVector;
	FVector CarryWalkPelvisReferenceLocal = FVector::ZeroVector;
	bool bCarryWalkMotionReferenceInitialized = false;
	bool bCarryReachBlendInitialized = false;
	/** Arm the lift-to-carry blend before replacing the single-node asset. */
	bool bCarryLiftExitBlendArmed = false;
	/** Arm the carry-to-place blend before the new clip becomes visible. */
	bool bCarryPlaceBlendArmed = false;
	bool bCarryReachHeightResolved = false;
	bool bCarryReleaseZeroPosePresented = false;
	/** Defer the pickup-pose swap one evaluated frame so the blend proxy can
	 * capture the current carry pose before its source animation changes. */
	bool bCarryLowerPosePending = false;
	/** Placement target is above the carried pose; keep the torso upright. */
	bool bCarryElevatedPlacement = false;
	UPROPERTY()
	TObjectPtr<UAnimSequence> CarryPickupSequence;
	UPROPERTY()
	TObjectPtr<UAnimSequence> CarryIdleSequence;
	UPROPERTY()
	TObjectPtr<UAnimSequence> CarryWalkSequence;

	UPROPERTY(Transient)
	TObjectPtr<UAnimSequence> CarryPlaceSequence;
	/** Pull must establish both hand contacts before the actor starts retreating. */
	bool bInteractionContactReady = false;
	uint8 SavedVisibilityBasedAnimTickOption = 0;
	bool bForcedPoseTick = false;
	TArray<FPrimitivePhysicsState> SavedTargetPhysics;
	struct FApproachPawnResponse
	{
		TWeakObjectPtr<UPrimitiveComponent> Primitive;
		ECollisionResponse Response = ECR_Block;
	};
	TArray<FApproachPawnResponse> SavedApproachPawnResponses;
	UPROPERTY(Transient)
	TObjectPtr<UPhysicsAsset> SavedMeshPhysicsAsset;
	ECollisionChannel SavedMeshObjectType = ECC_Pawn;
	UPROPERTY(Transient)
	TObjectPtr<UPhysicsConstraintComponent> LeftGripConstraint;
	UPROPERTY(Transient)
	TObjectPtr<UPhysicsConstraintComponent> RightGripConstraint;
	UPROPERTY()
	TObjectPtr<USphereComponent> LeftHandCollider;
	UPROPERTY()
	TObjectPtr<USphereComponent> RightHandCollider;
	bool bMeshCollisionConfigured = false;
	bool bTargetActorCollisionConfigured = false;
	bool bSavedTargetActorCollisionEnabled = true;
	int32 PhysicalContactStableFrames = 0;
	TOptional<float> PushCycleStartDistanceCm;
	FVector PhysicalLeftHandTarget = FVector::ZeroVector;
	FVector PhysicalRightHandTarget = FVector::ZeroVector;
	ECollisionEnabled::Type SavedMeshCollision = ECollisionEnabled::NoCollision;
	FCollisionResponseContainer SavedMeshResponses;
	TWeakObjectPtr<USceneComponent> SavedTargetParent;
	FName SavedTargetSocket;
};
