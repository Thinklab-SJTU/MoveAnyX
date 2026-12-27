#include "EgoLocomotionCatalog.h"
#include "PoseSearch/PoseSearchDatabase.h"
#include "Animation/AnimInstance.h"
#include "Animation/AnimSequence.h"

UEgoLocomotionCatalog* UEgoLocomotionCatalog::LoadDefault()
{
    return LoadObject<UEgoLocomotionCatalog>(nullptr, *EgoLocomotionAssets::ObjectPath(EgoLocomotionAssets::CatalogName));
}

bool UEgoLocomotionCatalog::ResolveRig(UClass*& OutAnimationClass, UPoseSearchDatabase*& OutStairs, FString& Error) const
{
    using namespace EgoLocomotionAssets;
    // Catalogs saved before the rig fields were introduced keep their original assets.
    const bool bLegacyDefault = GetPathName() == ObjectPath(CatalogName);
    OutAnimationClass = AnimationClass.LoadSynchronous();
    OutStairs = StairDatabase.LoadSynchronous();
    if (bLegacyDefault && AnimationClass.IsNull())
        OutAnimationClass = LoadClass<UAnimInstance>(nullptr, *(ObjectPath(BlueprintName) + TEXT("_C")));
    if (bLegacyDefault && StairDatabase.IsNull())
        OutStairs = LoadObject<UPoseSearchDatabase>(nullptr, *ObjectPath(StairDatabaseName));
    if (OutAnimationClass && OutStairs) return true;
    Error = FString::Printf(TEXT("Locomotion catalog %s requires a valid animation class and stair database"), *GetPathName());
    return false;
}

float FEgoTurnAction::EvaluateProgress(float NormalizedTime) const
{
    if (Progress.Num() < 2) return FMath::Clamp(NormalizedTime, 0.f, 1.f);
    const float Sample = FMath::Clamp(NormalizedTime, 0.f, 1.f) * (Progress.Num()-1);
    const int32 I = FMath::Min(FMath::FloorToInt(Sample), Progress.Num()-2);
    return FMath::Lerp(Progress[I], Progress[I+1], Sample-I);
}

int32 UEgoLocomotionCatalog::SelectTurn(float DesiredYaw) const
{
    int32 Best = INDEX_NONE;
    float Error = TNumericLimits<float>::Max();
    for (int32 I=0; I<TurnActions.Num(); ++I)
    {
        const auto& Turn = TurnActions[I];
        if (!Turn.Database || !Turn.Animation || DesiredYaw * Turn.NominalYaw <= 0) continue;
        const float Difference = FMath::Abs(DesiredYaw-Turn.NominalYaw);
        if (Difference < Error) { Best=I; Error=Difference; }
    }
    return Best;
}

bool UEgoLocomotionCatalog::Validate(FString& Error) const
{
    if (!FMath::IsFinite(StairEntryBlendSeconds) || StairEntryBlendSeconds < 0.f ||
        !FMath::IsFinite(StairExitBlendSeconds) || StairExitBlendSeconds < 0.f)
    { Error = TEXT("Invalid stair transition duration"); return false; }
    if (GroundActions.IsEmpty()) { Error = TEXT("Locomotion catalog has no ground actions"); return false; }
    for (const FVector& Point : IdleSolePoints)
        if (Point.ContainsNaN()) { Error = TEXT("Locomotion catalog contains a nonfinite sole sample"); return false; }
    TSet<FName> Names;
    TSet<float> Boundaries;
    for (const auto& Action : GroundActions)
    {
        if (Action.Name.IsNone() || Names.Contains(Action.Name) || !Action.Database ||
            !FMath::IsFinite(Action.MinimumSpeed) || Action.MinimumSpeed < 0 || Boundaries.Contains(Action.MinimumSpeed) ||
            !FMath::IsFinite(Action.ReferenceSpeed) || Action.ReferenceSpeed <= 0 ||
            !FMath::IsFinite(Action.MinPlayRate) || !FMath::IsFinite(Action.MaxPlayRate) ||
            Action.MinPlayRate <= 0 || Action.MaxPlayRate < Action.MinPlayRate)
        { Error = TEXT("Invalid action name, database, reference speed or playback bounds in locomotion catalog"); return false; }
        bool HasAnimation = false;
        for (int32 I = 0; I < Action.Database->GetNumAnimationAssets(); ++I)
            HasAnimation |= Action.Database->GetAnimationAsset(I) != nullptr;
        if (!HasAnimation) { Error = TEXT("Empty action database: ") + Action.Name.ToString(); return false; }
        Names.Add(Action.Name);
        Boundaries.Add(Action.MinimumSpeed);
    }
    if (!Boundaries.Contains(0.f) || !FMath::IsFinite(SpeedHysteresis) || SpeedHysteresis < 0 ||
        !FMath::IsFinite(MinimumActionTime) || MinimumActionTime < 0)
    { Error = TEXT("Invalid locomotion selection settings"); return false; }
    for (const auto& Turn : TurnActions)
    {
        if (Turn.Name.IsNone() || !Turn.Database || !Turn.Animation || Turn.Animation->GetPlayLength() <= 0 ||
            !FMath::IsFinite(Turn.NominalYaw) || FMath::Abs(Turn.NominalYaw)<1 || Turn.Progress.Num()<2)
        { Error = TEXT("Invalid turn action in locomotion catalog"); return false; }
    }
    return true;
}

int32 UEgoLocomotionCatalog::Select(float DesiredSpeed, int32 CurrentIndex) const
{
    if (!FMath::IsFinite(DesiredSpeed) || DesiredSpeed <= 0) return CurrentIndex;
    int32 Best = INDEX_NONE;
    float BestBoundary = -1.f;
    const bool HasCurrent = GroundActions.IsValidIndex(CurrentIndex);
    for (int32 I = 0; I < GroundActions.Num(); ++I)
    {
        const auto& Action = GroundActions[I];
        if (!Action.Database || Action.ReferenceSpeed <= 0) continue;
        float Boundary = Action.MinimumSpeed;
        if (HasCurrent && Boundary > 0.f)
            Boundary += Action.MinimumSpeed > GroundActions[CurrentIndex].MinimumSpeed ? SpeedHysteresis : -SpeedHysteresis;
        if (DesiredSpeed >= Boundary && Action.MinimumSpeed > BestBoundary)
        { Best = I; BestBoundary = Action.MinimumSpeed; }
    }
    return Best;
}

float UEgoLocomotionCatalog::PlaybackRate(int32 Index, float Speed) const
{
    if (!GroundActions.IsValidIndex(Index)) return 1.f;
    const auto& Action = GroundActions[Index];
    return FMath::Clamp(Speed / Action.ReferenceSpeed, Action.MinPlayRate, Action.MaxPlayRate);
}
