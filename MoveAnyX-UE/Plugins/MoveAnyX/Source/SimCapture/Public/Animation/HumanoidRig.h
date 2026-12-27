#pragma once

#include "CoreMinimal.h"
#include "Engine/AssetUserData.h"
#include "HumanoidRig.generated.h"

class USkeletalMesh;
class USkeletalMeshComponent;
class UAnimSequence;
struct FReferenceSkeleton;
struct FPoseContext;

/** Optional semantic bindings for a skeletal mesh with custom bone names or axes. */
UCLASS(BlueprintType, EditInlineNew, CollapseCategories)
class SIMCAPTURE_API UHumanoidRig : public UAssetUserData
{
	GENERATED_BODY()

public:
	/** Semantic roles such as pelvis, motion_root, left_hip, left_knee and left_wrist. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Skeleton")
	TMap<FName, FName> Bones;

	/** Mesh-space forward. Zero uses the reference pose's bilateral landmarks. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Skeleton")
	FVector Forward = FVector::ZeroVector;

	/** Ankle-local support point, keyed by left_ankle or right_ankle. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Skeleton")
	TMap<FName, FVector> SolePoints;

	/** Positive flexion axis in the joint parent's frame, keyed by an elbow or knee role. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Joint Limits")
	TMap<FName, FVector> HingeFlexionAxes;

	/** Minimum and maximum signed flexion in degrees, keyed by an elbow or knee role. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Joint Limits")
	TMap<FName, FVector2D> HingeFlexionDegrees;
};

namespace HumanoidRig
{
	struct FLeg
	{
		FName Hip, Knee, Ankle, Foot;
		bool IsValid() const { return !Ankle.IsNone(); }
	};

	/** Sample with the render mesh's skin influences in their bind-bone frames. */
	struct FSoleSample
	{
		struct FWeight
		{
			FName Bone;
			FVector Local;
			float Weight;
		};
		TArray<FWeight, TInlineAllocator<4>> Weights;
	};

	// A fingertip marker or a point on the rendered distal finger / rigid hand.
	struct FPressContact
	{
		FSoleSample Surface;
		FName Distal;
		float WristReachCm = 0;
		SIMCAPTURE_API FVector WorldPosition(const USkeletalMeshComponent& Mesh) const;
	};
	SIMCAPTURE_API bool ResolvePressContact(const USkeletalMeshComponent& Mesh, bool bLeft, FPressContact& Contact);
	SIMCAPTURE_API FName SidedRole(bool bLeft, const TCHAR* Role);
	SIMCAPTURE_API FName ResolveBone(const FReferenceSkeleton& Skeleton, FName Role,
		const UHumanoidRig* Profile = nullptr);
	SIMCAPTURE_API FName ResolveBone(const USkeletalMesh& Mesh, FName Role);
	SIMCAPTURE_API void LockHorizontalTranslation(FPoseContext& Output, FName Bone, const FTransform& ComponentWorld);
	SIMCAPTURE_API TArray<FName> ResolveMotionRootCandidates(const USkeletalMesh& Mesh);
	SIMCAPTURE_API FLeg ResolveLeg(const FReferenceSkeleton& Skeleton, bool bLeft,
		const UHumanoidRig* Profile = nullptr);
	SIMCAPTURE_API FLeg ResolveLeg(const USkeletalMesh& Mesh, bool bLeft);
	SIMCAPTURE_API FVector ResolveForward(const USkeletalMesh& Mesh, const FQuat& MeshToUpright = FQuat::Identity);
	SIMCAPTURE_API FVector ResolveClipForward(const USkeletalMesh& Mesh, const UAnimSequence& Sequence,
		float StartTime, float EndTime, const FQuat& MeshToUpright = FQuat::Identity);
	SIMCAPTURE_API bool SampleBoneComponent(const UAnimSequence& Sequence, FName Bone, double Time,
		FTransform& OutTransform);
	/** Sample a landmark with the same horizontal motion-root lock used in interaction playback. */
	SIMCAPTURE_API bool SampleAnchoredBoneWorld(const USkeletalMesh& Mesh, const UAnimSequence& Sequence,
		FName Bone, double Time, const FTransform& ComponentWorld, FTransform& Result, bool bConstrainBoneLengths = false);
	SIMCAPTURE_API TOptional<FVector> ResolveSolePoint(const USkeletalMesh& Mesh, bool bLeft, const FLeg& Leg);
	SIMCAPTURE_API TArray<FSoleSample> BuildSkinSamples(const USkeletalMesh& Mesh, FName RegionRoot,
		TConstArrayView<FName> ExcludedRoots = {}, int32 SurfaceSamplesPerSection = 0);
	SIMCAPTURE_API bool ResolveRigidHandAxes(const USkeletalMesh& Mesh, FName Wrist, bool bLeft,
		FVector& FingerAxis, FVector& PalmAxis, FVector* OutCenterLocal = nullptr);
}
