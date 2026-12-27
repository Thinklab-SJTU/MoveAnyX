#pragma once

#include "CoreMinimal.h"
#include "Engine/DataAsset.h"
#include "EgoVaultTypes.h"
#include "EgoDropTypes.h"
#include "EgoLocomotionCatalog.generated.h"

class UPoseSearchDatabase;
class UAnimSequence;
class UAnimInstance;

namespace EgoLocomotionAssets
{
    inline constexpr TCHAR AssetRoot[] = TEXT("/Game/AutoLocomotion");
    inline constexpr TCHAR CatalogName[] = TEXT("DA_LocomotionCatalog");
    inline constexpr TCHAR BlueprintName[] = TEXT("ABP_SMPL_AutoLocomotion");
    inline constexpr TCHAR WalkDatabaseName[] = TEXT("PSD_Walk");
    inline constexpr TCHAR StairDatabaseName[] = TEXT("PSD_Stair");

    inline FString PackagePath(const TCHAR* Name) { return FString(AssetRoot) / Name; }
    inline FString ObjectPath(const TCHAR* Name) { return PackagePath(Name) + TEXT(".") + Name; }
}

/** One reusable action family. Its database owns the clips and pose matching. */
USTRUCT(BlueprintType)
struct MOVEANYX_API FEgoGroundAction
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action") FName Name;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action") TObjectPtr<UPoseSearchDatabase> Database;
    // Lower selection boundary in cm/s; independent of the authored stride speed.
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action", meta=(ClampMin="0")) float MinimumSpeed = 0.f;
    // Authored planar pelvis displacement / clip duration at playback rate 1.
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action", meta=(ClampMin="1")) float ReferenceSpeed = 120.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action", meta=(ClampMin="0.05", ClampMax="3")) float MinPlayRate = .1f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action", meta=(ClampMin="0.05", ClampMax="3")) float MaxPlayRate = 2.f;
};

USTRUCT(BlueprintType)
struct MOVEANYX_API FEgoTurnAction
{
    GENERATED_BODY()
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Turn") FName Name;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Turn") TObjectPtr<UPoseSearchDatabase> Database;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Turn") TObjectPtr<UAnimSequence> Animation;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Turn") float NominalYaw = 90.f;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="Turn") float MeasuredYaw = 0.f;
    // Authored turn timing normalized to [0,1]; the actor owns world rotation.
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="Turn") TArray<float> Progress;
    float EvaluateProgress(float NormalizedTime) const;
};

/** Policy configuration, separate from the manual ground IK and stair executor. */
USTRUCT(BlueprintType)
struct MOVEANYX_API FEgoRequestedAction
{
    GENERATED_BODY()
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action") FName Name;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action") TObjectPtr<UPoseSearchDatabase> Database;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action") TObjectPtr<UAnimSequence> Animation;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action") float ReferenceSpeed = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action") bool bJump = false;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action") float TakeoffTime = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action") float LandingTime = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Action") float JumpHeight = 0.f;
};

/** One low-obstacle action; flight measurements come from the source clip. */
USTRUCT(BlueprintType)
struct MOVEANYX_API FEgoObstacleJump
{
    GENERATED_BODY()
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="Traversal") TObjectPtr<UPoseSearchDatabase> Database;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="Traversal") TObjectPtr<UAnimSequence> Animation;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="Traversal") float LandingTime = 0.f;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="Traversal") float Height = 0.f;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="Traversal") float Distance = 0.f;
    // Bounds on adaptation of the measured animation, not arbitrary obstacle thresholds.
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Traversal", meta=(ClampMin="1", ClampMax="1.5")) float MaxHeightScale = 1.25f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Traversal", meta=(ClampMin="0.5", ClampMax="1")) float MinDistanceScale = .8f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Traversal", meta=(ClampMin="1", ClampMax="1.5")) float MaxDistanceScale = 1.2f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Traversal", meta=(ClampMin="0", ClampMax="10")) float Clearance = 3.f;
};

USTRUCT(BlueprintType)
struct MOVEANYX_API FEgoStairLeg
{
    GENERATED_BODY()
    UPROPERTY(EditAnywhere, Category="Rig") FName Hip;
    UPROPERTY(EditAnywhere, Category="Rig") FName Knee;
    UPROPERTY(EditAnywhere, Category="Rig") FName Ankle;
    UPROPERTY(EditAnywhere, Category="Rig") FName Toe;
    UPROPERTY(EditAnywhere, Category="Rig") FName ContactCurve;

    FEgoStairLeg() = default;
    FEgoStairLeg(FName InHip, FName InKnee, FName InAnkle, FName InToe)
        : Hip(InHip), Knee(InKnee), Ankle(InAnkle), Toe(InToe) {}
};

/** Semantic bone roles for the common terrain solver. */
USTRUCT(BlueprintType)
struct MOVEANYX_API FEgoStairSkeleton
{
    GENERATED_BODY()
    UPROPERTY(EditAnywhere, Category="Rig") FName Pelvis = TEXT("pelvis");
    UPROPERTY(EditAnywhere, Category="Rig") FEgoStairLeg Left = {
        TEXT("left_hip"), TEXT("left_knee"), TEXT("left_ankle"), TEXT("left_foot")};
    UPROPERTY(EditAnywhere, Category="Rig") FEgoStairLeg Right = {
        TEXT("right_hip"), TEXT("right_knee"), TEXT("right_ankle"), TEXT("right_foot")};
    UPROPERTY(EditAnywhere, Category="Rig", meta=(ClampMin="0")) float SoleDepthCm = 3.5f;
    UPROPERTY(EditAnywhere, Category="Rig", meta=(ClampMin="0")) float ForefootExtensionCm = 8.5f;
    // Optional calibrated envelope in ankle-local axes for lifting across stair edges.
    UPROPERTY(EditAnywhere, Category="Rig") TArray<FVector> SoleEnvelopeCm = {
        FVector(-2.5, 5.2, -6.0), FVector(0, 5.6, -6.0), FVector(2.5, 5.2, -6.0),
        FVector(-3.4, 6.7, -2.2), FVector(0, 6.8, -2.2), FVector(3.4, 6.7, -2.2),
        FVector(-4.3, 6.2, 10.0), FVector(0, 6.6, 10.0), FVector(4.3, 6.2, 10.0),
        FVector(-3.5, 6.4, 17.0), FVector(0, 6.8, 20.0), FVector(3.5, 6.4, 17.0)};
    UPROPERTY(EditAnywhere, Category="Rig") TArray<FVector> RearHeelEnvelopeCm = {
        FVector(-1.7, 3.7, -6.), FVector(1.7, 3.7, -6.),
        FVector(-1.7, 6., -5.2), FVector(1.7, 6., -5.2)};

    const FEgoStairLeg& Leg(int32 Side) const { return Side == 0 ? Left : Right; }
    FName ContactCurve(int32 Side) const
    {
        const FName Name = Leg(Side).ContactCurve;
        return Name.IsNone() ? FName(Side == 0 ? TEXT("footplant_l") : TEXT("footplant_r")) : Name;
    }
};

UCLASS(BlueprintType)
class MOVEANYX_API UEgoLocomotionCatalog : public UDataAsset
{
    GENERATED_BODY()
public:
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Rig") TSoftClassPtr<UAnimInstance> AnimationClass;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Rig") TSoftObjectPtr<UPoseSearchDatabase> StairDatabase;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Rig") FEgoStairSkeleton StairSkeleton;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Transitions", meta=(ClampMin="0", Units="s"))
    float StairEntryBlendSeconds = .45f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Transitions", meta=(ClampMin="0", Units="s"))
    float StairExitBlendSeconds = .45f;
    /** Optional geometry for aligning an idle pose to the capsule's floor at startup. */
    UPROPERTY(EditAnywhere, Category="Rig") TArray<FVector> IdleSolePoints;
    static UEgoLocomotionCatalog* LoadDefault();
    bool ResolveRig(UClass*& OutAnimationClass, UPoseSearchDatabase*& OutStairs, FString& Error) const;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Traversal") TObjectPtr<UEgoDropProfile> DropProfile;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Traversal") TObjectPtr<UEgoVaultProfile> VaultProfile;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Traversal") TArray<TObjectPtr<UEgoVaultProfile>> VaultProfiles;
    // Backward compatibility for previously saved catalogs; retained two-hand data.
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="Traversal") FEgoVaultAction Vault;
    UFUNCTION(BlueprintPure, Category="Traversal") FEgoVaultAction GetVaultAction() const { return VaultProfile ? VaultProfile->Action : Vault; }
    const FEgoVaultAction& ActiveVault() const { return VaultProfile ? VaultProfile->Action : Vault; }
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Traversal") FEgoObstacleJump ObstacleJump;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Actions") TObjectPtr<UPoseSearchDatabase> IdleDatabase;
    // Explicit requests are never candidates for forward navigation's speed policy.
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Actions") TArray<FEgoRequestedAction> RequestedActions;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Actions") TArray<FEgoGroundAction> GroundActions;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Actions") TArray<FEgoTurnAction> TurnActions;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Selection", meta=(ClampMin="45", ClampMax="180")) float TurnEnterAngle = 65.f;
    // Enter above boundary + margin, leave below boundary - margin (cm/s).
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Selection", meta=(ClampMin="0")) float SpeedHysteresis = 14.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Selection", meta=(ClampMin="0")) float MinimumActionTime = .4f;

    int32 Select(float DesiredSpeed, int32 CurrentIndex) const;
    float PlaybackRate(int32 Index, float Speed) const;
    int32 SelectTurn(float DesiredYaw) const;
    bool Validate(FString& Error) const;
};
