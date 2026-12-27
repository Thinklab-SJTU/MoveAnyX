// Copyright (c) 2026 MoveAnyX. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Animation/AnimSingleNodeInstance.h"
#include "Animation/AnimSingleNodeInstanceProxy.h"
#include "Animation/PoseSnapshot.h"
#include "NavigationFootSurface.h"
#include "NavigationInPlaceAnimInstance.generated.h"

class UAnimSequence;
class UAnimationAsset;
class AActor;
class USkeletalMesh;

/** Single-node proxy that removes authored horizontal trajectory from the pose. */
struct FNavigationInPlaceAnimInstanceProxy : public FAnimSingleNodeInstanceProxy
{
	FNavigationInPlaceAnimInstanceProxy() = default;
	explicit FNavigationInPlaceAnimInstanceProxy(UAnimInstance* Instance)
		: FAnimSingleNodeInstanceProxy(Instance) {}

	virtual bool Evaluate(FPoseContext& Output) override;
	virtual void PreUpdate(UAnimInstance* InAnimInstance, float DeltaSeconds) override;
	void SetHandContactTargets(
		bool bEnabled, const FVector& LeftTargetComponent,
		const FVector& RightTargetComponent, float Alpha,
		bool bSurfaceConstraintEnabled = false,
		const FVector& LeftSurfacePointComponent = FVector::ZeroVector,
		const FVector& LeftSurfaceNormalComponent = FVector::ZeroVector,
		const FVector& RightSurfacePointComponent = FVector::ZeroVector,
		const FVector& RightSurfaceNormalComponent = FVector::ZeroVector,
		float SurfaceClearanceCm = 0.0f);
	void SetFingerGripTargets(bool bEnabled,
		const TArray<FVector>& LeftTargetsComponent,
		const TArray<FVector>& RightTargetsComponent,
		const FVector& LeftSurfaceNormalComponent,
		const FVector& RightSurfaceNormalComponent,
		const FVector& BoxCenterComponent,
		const FVector& BoxAxisXComponent,
		const FVector& BoxAxisYComponent,
		const FVector& BoxAxisZComponent,
		const FVector& BoxHalfExtentCm, float Alpha,
		bool bAlignWrist);
	static constexpr float PushReleaseSeconds = 0.3f;
	// Contact IK is a pose-preserving polish pass, never a motion generator.
	static constexpr float HandIKMaxCorrectionCm = 4.0f;
	// Surface metadata comes from exact actor-local geometry and preserves the
	// calibrated local grip.  Allow it to remove locomotion drift without the
	// robust outlier fade used for unverified point targets.
	static constexpr float HandIKMaxSurfaceTangentialCorrectionCm = 40.0f;
	static constexpr float HandIKFullWeightErrorCm = 3.0f;
	static constexpr float HandIKRejectErrorCm = 12.0f;
	// A trusted collision surface may require more normal travel than ordinary
	// retarget jitter, either to resolve penetration or close an air gap. This
	// remains rotation-only two-bone IK: no segment stretch is introduced.
	static constexpr float HandIKMaxSurfaceCorrectionCm = 40.0f;
	bool IsPushReleaseComplete() const { return !bBlendRootAndPelvis || PoseBlendElapsedSeconds >= PushReleaseSeconds; }
	float GetUpperBodyTimeSeconds() const { return UpperBodyTimeSeconds; }
	bool IsLeftFootPlanted() const { return FootLocks[0].bPlanted && FootLocks[0].Alpha >= 0.99f; }
	bool IsRightFootPlanted() const { return FootLocks[1].bPlanted && FootLocks[1].Alpha >= 0.99f; }
	float GetLeftFootLockErrorCm() const { return FootLocks[0].ErrorCm; }
	float GetRightFootLockErrorCm() const { return FootLocks[1].ErrorCm; }
	float GetMaxFootLockErrorCm() const { return MaxFootLockErrorCm; }
	const TArray<float>& GetFlatFloorSoleClearancesCm() const { return FlatFloorSoleClearancesCm; }
	const TArray<float>& GetFlatFloorSoleTraceCm() const { return FlatFloorSoleTraceCm; }
	const TArray<FVector>& GetLowerBodyNavigationTrace() const { return LowerBodyNavigationTrace; }

private:
	struct FLeg;
	struct FNavigationFootLock;
	void ApplyPoseBlend(FPoseContext& Output);
	void ApplyUpperBodyOverlay(FPoseContext& Output);
	void AlignFlatLocomotionHeight(FPoseContext& Output);
	void ApplyFootLocks(FPoseContext& Output);
	void KeepFlatSupportWithinReach(FPoseContext& Output, FCSPose<FCompactPose>& Pose);
	void ApplyFlatFloorClearance(FPoseContext& Output);
	void RecordFootLockError(const FPoseContext& Output);
	bool SampleFlatFloorClearances(const FPoseContext& Output, FCSPose<FCompactPose>& Pose,
		float (&Heights)[2]) const;
	void AppendFlatFloorTrace(const FPoseContext& Output);
	void AppendLowerBodyTrace(const FPoseContext& Output);
	bool SolveFootLock(FPoseContext& Output, FNavigationFootLock& Lock, const FLeg& Leg,
		const FVector& TargetWorld, float Alpha);
	void ApplyHandContactIK(FPoseContext& Output) const;
	bool SolveHandContact(
		FPoseContext& Output, FName Shoulder, FName Elbow, FName Wrist,
		const FVector& TargetComponent, float Alpha,
		const FVector& SurfacePointComponent,
		const FVector& SurfaceNormalComponent,
		float SurfaceClearanceCm, bool bRightHand) const;
	/** Close an acquired hand around the contacted surface using the same
	 * component-space anatomical curl axis as the interaction solver. */
	void CurlContactFingers(FPoseContext& Output, const TCHAR* Side,
		const FVector& SurfaceNormalComponent, float Alpha) const;
	/** Fit digit rotations to the moving box OBB without writing the palm,
	 * wrist, forearm, or any other ancestor. */
	void FitAuthoredFingersToBox(FPoseContext& Output, const TCHAR* Side,
		int32 HandIndex, float Alpha) const;
	/** Fit all five visible digits to stable points on the contacted object. */
	bool SolveFingerGripTarget(FPoseContext& Output, const TCHAR* Side,
		const TCHAR* Finger, const FVector& TargetComponent,
		const FVector& SurfaceNormalComponent, float Alpha) const;
	/** Rotate the wrist before finger fitting so the authored hand does not point
	 * into the contacted surface and demand anatomically impossible extension. */
	bool AlignWristForFingerGrip(FPoseContext& Output, const TCHAR* Side,
		const FVector& SurfaceNormalComponent, float Alpha,
		float MaxCorrectionDegrees = 180.0f) const;
	uint32 PoseBlendSerial = 0;
	uint32 ActivePoseBlendSerial = 0;
	float PoseBlendDurationSeconds = 0.0f;
	float PoseBlendElapsedSeconds = 0.0f;
	TArray<FTransform> PoseBlendSource;
	TArray<FQuat> PoseBlendTargetHistory;
	TOptional<FQuat> PoseBlendPelvisComponentTarget;
	TOptional<double> PoseBlendSourcePelvisZ;
	FPoseSnapshot ExternalBlendSourceSnapshot;
	bool bExternalBlendSourcePending = false;
	bool bBlendRootAndPelvis = false;
	bool bBlendPelvisTranslation = false;
	bool bRebasedEntryPose = false;
	bool bGroundClipOrigin = false;
	TOptional<double> GroundedClipOriginOffsetCm;
	bool bPreserveFootLocksDuringPoseBlend = false;
	bool bAcquireSupportAtPoseBlendStart = false;

	// Imported locomotion clips are not guaranteed to have matching first and
	// last keys.  Preserve the last rendered locomotion pose across a time wrap
	// and ease into the new cycle before foot locking is evaluated.
	static constexpr float BaseLoopBlendSeconds = 0.10f;
	float PreviousBaseSampleTimeSeconds = -1.0f;
	float BaseLoopBlendElapsedSeconds = BaseLoopBlendSeconds;
	TArray<FTransform> BaseLoopSourcePose;
	TArray<FTransform> LastBaseLoopPose;

	uint32 UpperBodyOverlaySerial = 0;
	uint32 ActiveUpperBodyOverlaySerial = 0;
	const UAnimSequence* UpperBodyAnimation = nullptr;
	FName UpperBodyRootBone = TEXT("spine1");
	float UpperBodyStartTimeSeconds = 0.0f;
	float UpperBodyEndTimeSeconds = 0.0f;
	float UpperBodyTimeSeconds = 0.0f;
	float UpperBodyPlayRate = 1.0f;
	float UpperBodyLoopBlendSeconds = 0.0f;
	float UpperBodyBlendDurationSeconds = 0.0f;
	float UpperBodyBlendElapsedSeconds = 0.0f;
	float UpperBodyBlendStartAlpha = 0.0f;
	float UpperBodyTargetAlpha = 0.0f;
	float UpperBodyAlpha = 0.0f;
	bool bHandContactIKEnabled = false;
	FVector LeftHandContactComponent = FVector::ZeroVector;
	FVector RightHandContactComponent = FVector::ZeroVector;
	FVector LeftHandSurfacePointComponent = FVector::ZeroVector;
	FVector RightHandSurfacePointComponent = FVector::ZeroVector;
	FVector LeftHandSurfaceNormalComponent = FVector::ZeroVector;
	FVector RightHandSurfaceNormalComponent = FVector::ZeroVector;
	float HandSurfaceClearanceCm = 0.0f;
	bool bHandSurfaceConstraintEnabled = false;
	float HandContactIKAlpha = 0.0f;
	TOptional<FQuat> GripWristComponentRotations[2];
	FVector GripBoxHalfExtentCm = FVector::ZeroVector;
	FTransform ComponentToGripBox;
	TWeakObjectPtr<AActor> ElbowHistoryGripTarget;
	double ElbowHistoryTime = -1.0;
	double ElbowHistoryDeltaSeconds = 0.0;
	TOptional<FVector> PreviousElbowPoleInBox[2];
	mutable TOptional<FVector> EvaluatedElbowPoleInBox[2];
	FVector FingerGripTargetsComponent[2][5];
	FVector FingerGripSurfaceNormalComponent[2] = {
		FVector::ZeroVector, FVector::ZeroVector};
	float FingerGripAlpha = 0.0f;
	bool bFingerGripTargetsEnabled = false;
	bool bFingerGripAlignWrist = true;
	FVector FingerGripBoxCenterComponent = FVector::ZeroVector;
	FVector FingerGripBoxAxesComponent[3] = {
		FVector::ForwardVector, FVector::RightVector, FVector::UpVector};
	FVector FingerGripBoxHalfExtentCm = FVector::ZeroVector;
	bool bFingerGripBoxValid = false;

	/** Flat-ground HoiNav counterpart of EgoStairs::FFoot.  Contact comes from
	 * the evaluated gait pose, while the support target remains in world space. */
	struct FNavigationFootLock
	{
		bool bPlanted = false;
		FVector AnchorWorld = FVector::ZeroVector;
		FQuat AnchorWorldRotation = FQuat::Identity;
		FVector KneePoleWorld = FVector::ZeroVector;
		bool bHasKneePole = false;
		bool bWaitForNewContactPhase = false;
		TOptional<FVector> LastSolvedWorld;
		FVector ReleaseOffsetWorld = FVector::ZeroVector;
		float ReleaseElapsedSeconds = 0.0f;
		float ReleaseDurationSeconds = 0.0f;
		float Alpha = 0.0f;
		float ErrorCm = 0.0f;
	};
	FNavigationFootLock FootLocks[2];
	FTransform FootLockComponentWorld = FTransform::Identity;
	FVector FootLockForwardWorld = FVector::ForwardVector;
	FQuat ClipYawRotation = FQuat::Identity;
	FName PelvisBone;
	TArray<FName> MotionRootBones;
	const UAnimationAsset* FootLockAnimation = nullptr;
	struct FLeg
	{
		FName Hip;
		FName Knee;
		FName Foot;
	};
	FLeg FootLockLegs[2];
	TWeakObjectPtr<USkeletalMesh> FootSurfaceMesh;
	FName SurfaceBones[2];
	TArray<NavigationFootLock::FSoleSample> SoleSamples[2];
	TOptional<double> FlatFloorZ;
	TOptional<double> FlatLocomotionHeightCorrectionCm;
	FVector FlatSupportReachCorrectionWorld = FVector::ZeroVector;
	TArray<float> FlatFloorSoleClearancesCm;
	TArray<float> FlatFloorSoleTraceCm;
	TArray<FVector> LowerBodyNavigationTrace;
	float FootLockDeltaSeconds = 0.0f;
	float MaxFootLockErrorCm = 0.0f;
	bool bFootContact[2] = {false, false};
	bool bHasFootPlantCurve[2] = {false, false};
	float FootContactEnterZ[2] = {0.0f, 0.0f};
	float FootContactExitZ[2] = {0.0f, 0.0f};
	bool bFootLockComponentReady = false;
	int32 FootLockWarmupFrames = 0;
	bool bResetFootLocks = true;
	// Give the capsule time to enter the predicted landing anchor's reachable
	// leg workspace before reporting a fully planted foot.  At 30 fps this is
	// about five frames, versus the two-frame snap that visibly lifted ankles.
	static constexpr float FootLockBlendInSpeed = 6.0f;
};

/** Runtime-only navigation player; the source animation asset remains unchanged. */
UCLASS(Transient, NotBlueprintable)
class MOVEANYX_API UNavigationInPlaceAnimInstance : public UAnimSingleNodeInstance
{
	GENERATED_BODY()

public:
	bool IsPushReleaseComplete() const;
	/** Exact source time currently evaluated by the navigation upper-body layer. */
	float GetUpperBodyTimeSeconds() const;
	bool IsLeftFootPlanted() const;
	bool IsRightFootPlanted() const;
	float GetLeftFootLockErrorCm() const;
	float GetRightFootLockErrorCm() const;
	float GetMaxFootLockErrorCm() const;
	/** Left and right mesh-sole heights above the current flat floor (cm). */
	UFUNCTION(BlueprintPure, Category = "Humanoid|Navigation")
	TArray<float> GetFlatFloorSoleClearancesCm() const;
	/** Paired sole heights for source, blended source, locked pose, and final pose. */
	UFUNCTION(BlueprintPure, Category = "Humanoid|Navigation")
	TArray<float> GetFlatFloorSoleTraceCm() const;
	/** World positions of pelvis and both ankles after clip alignment and before support IK. */
	UFUNCTION(BlueprintPure, Category = "Humanoid|Navigation")
	TArray<FVector> GetLowerBodyNavigationTrace() const;
	/** Suspend floor correction while the caller measures the ungrounded entry pelvis. */
	void SetFlatFloorCorrectionEnabled(bool bEnabled) { bFlatFloorCorrectionEnabled = bEnabled; }
	void SetGroundClipOriginEnabled(bool bEnabled) { bGroundClipOrigin = bEnabled; }
	void SetClipYawOffset(float Degrees)
	{
		ClipYawOffset = FRotator(0.0f, Degrees, 0.0f).Quaternion();
	}
	static FName ResolvePelvisBone(const USkeletalMesh& Mesh, FName Binding = NAME_None);
	void SetPelvisBone(FName Bone) { PelvisBinding = Bone; }
	bool PreservesGroundedInteractionHeight() const { return PoseBlendSourcePelvisZ.IsSet(); }
	/** Cross-fade from the pose visible before navigation took ownership. */
	void RequestPoseBlendFromSnapshot(
		const FPoseSnapshot& Snapshot,
		float DurationSeconds,
		bool bBlendRootAndPelvis = false,
		bool bBlendPelvisTranslation = false,
		bool bPreserveFootLocks = false,
		bool bRebasedEntryPose = false,
		TOptional<double> GroundedSourcePelvisZ = {});

	/** Layer an authored upper body over the navigation locomotion pose. */
	bool ConfigureUpperBodyOverlay(
		UAnimSequence* Animation,
		float StartTimeSeconds,
		float EndTimeSeconds,
		float PlayRate,
		float BlendInSeconds,
		float LoopBlendSeconds,
		FName UpperBodyRoot = TEXT("spine1"));

	/** Fade the upper-body layer out while navigation remains active. */
	void ClearUpperBodyOverlay(float BlendOutSeconds);

	/** Pin both wrists to fixed points in the target actor's local space. */
	bool ConfigureHandContactIK(
		AActor* Target,
		const FVector& LeftContactLocal,
		const FVector& RightContactLocal,
		float Alpha = 1.0f);
	bool ConfigureRigidHandGrip(AActor* Target, const FVector& LeftWristLocal,
		const FVector& RightWristLocal, const FRotator& LeftWristRotationLocal,
		const FRotator& RightWristRotationLocal, const FVector& BoxHalfExtentCm);
	/** Keep the nearest tracked hand joint at two rigid contact planes. A
	 * negative clearance represents bone-centre-to-skin thickness. */
	bool ConfigureHandSurfaceContactIK(
		AActor* Target,
		const FVector& LeftContactLocal,
		const FVector& RightContactLocal,
		const FVector& LeftSurfacePointLocal,
		const FVector& LeftSurfaceNormalLocal,
		const FVector& RightSurfacePointLocal,
		const FVector& RightSurfaceNormalLocal,
		float SurfaceClearanceCm = 4.5f,
		float Alpha = 1.0f);
	void SetHandContactIKAlpha(float Alpha);
	void ClearHandContactIK();
	void RefreshHandContactIKTargets();
	/** Store object-local fingertip contacts; they follow the moving prop. */
	bool ConfigureFingerGripTargets(AActor* Target,
		const TArray<FVector>& LeftTargetsLocal,
		const TArray<FVector>& RightTargetsLocal,
		const FVector& LeftSurfaceNormalLocal,
		const FVector& RightSurfaceNormalLocal,
		const FVector& BoxCenterLocal,
		const FVector& BoxHalfExtentCm, float Alpha = 1.0f,
		bool bAlignWrist = true);
	void ClearFingerGripTargets();

protected:
	virtual FAnimInstanceProxy* CreateAnimInstanceProxy() override;

private:
	bool bFlatFloorCorrectionEnabled = true;
	FQuat ClipYawOffset = FQuat::Identity;
	FName PelvisBinding;
	friend struct FNavigationInPlaceAnimInstanceProxy;
	FPoseSnapshot ExternalBlendSourceSnapshot;
	float PoseBlendDurationSeconds = 0.0f;
	TOptional<double> PoseBlendSourcePelvisZ;
	bool bBlendRootAndPelvis = false;
	bool bBlendPelvisTranslation = false;
	bool bRebasedEntryPose = false;
	bool bGroundClipOrigin = false;
	bool bPreserveFootLocksDuringPoseBlend = false;
	uint32 PoseBlendSerial = 0;

	UPROPERTY(Transient)
	TObjectPtr<UAnimSequence> UpperBodyAnimation;
	float UpperBodyStartTimeSeconds = 0.0f;
	float UpperBodyEndTimeSeconds = 0.0f;
	float UpperBodyPlayRate = 1.0f;
	float UpperBodyBlendSeconds = 0.0f;
	float UpperBodyLoopBlendSeconds = 0.0f;
	FName UpperBodyRootBone = TEXT("spine1");
	bool bUpperBodyOverlayEnabled = false;
	uint32 UpperBodyOverlaySerial = 0;

	UPROPERTY(Transient)
	TWeakObjectPtr<AActor> HandContactTarget;
	FVector LeftHandContactLocal = FVector::ZeroVector;
	FVector RightHandContactLocal = FVector::ZeroVector;
	FVector LeftHandSurfacePointLocal = FVector::ZeroVector;
	FVector RightHandSurfacePointLocal = FVector::ZeroVector;
	FVector LeftHandSurfaceNormalLocal = FVector::ZeroVector;
	FVector RightHandSurfaceNormalLocal = FVector::ZeroVector;
	float HandSurfaceClearanceCm = 0.0f;
	bool bHandSurfaceConstraintEnabled = false;
	float HandContactIKAlpha = 0.0f;
	bool bHandContactIKEnabled = false;
	TOptional<FQuat> GripWristLocalRotations[2];
	FVector GripBoxHalfExtentCm = FVector::ZeroVector;
	UPROPERTY(Transient)
	TWeakObjectPtr<AActor> FingerGripTarget;
	TArray<FVector> LeftFingerGripTargetsLocal;
	TArray<FVector> RightFingerGripTargetsLocal;
	FVector LeftFingerGripSurfaceNormalLocal = FVector::ZeroVector;
	FVector RightFingerGripSurfaceNormalLocal = FVector::ZeroVector;
	FVector FingerGripBoxCenterLocal = FVector::ZeroVector;
	FVector FingerGripBoxHalfExtentCm = FVector::ZeroVector;
	float FingerGripAlpha = 0.0f;
	bool bFingerGripTargetsEnabled = false;
	bool bFingerGripAlignWrist = true;
};
