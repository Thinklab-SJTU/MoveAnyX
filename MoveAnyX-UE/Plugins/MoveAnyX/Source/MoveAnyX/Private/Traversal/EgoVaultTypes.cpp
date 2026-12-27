#include "EgoVaultTypes.h"

namespace
{
float Smooth(float X) { X = FMath::Clamp(X, 0.f, 1.f); return X * X * (3.f - 2.f * X); }
}
float FEgoVaultHand::Weight(float T) const
{
    if (T <= Enter || T >= Exit) return 0.f;
    if (T < Plant) return Smooth((T - Enter) / FMath::Max(.001f, Plant - Enter));
    if (T <= Release) return 1.f;
    return 1.f - Smooth((T - Release) / FMath::Max(.001f, Exit - Release));
}
float FEgoVaultAction::HeightWeight(float T) const
{
    // Adapt the airborne/support section without moving either ground endpoint.
    return Smooth(T / .25f) * (1.f - Smooth((T - Duration + .30f) / .30f));
}
FEgoVaultAction FEgoVaultAction::ToWorldScale(float Scale) const
{
    FEgoVaultAction World = *this;
    World.ReferenceHeight *= Scale;
    World.PelvisHeight *= Scale;
    World.MaxHeightAdjustment *= Scale;
    World.MaxLowerHeightAdjustment *= Scale;
    World.MaxHandCorrection *= Scale;
    World.MaxSupportLowering *= Scale;
    World.PalmClearance *= Scale;
    World.UnplantedHandClearance *= Scale;
    for (float& Radius : World.BodyRadii) Radius *= Scale;
    for (FEgoVaultHand& Hand : World.Hands)
    {
        Hand.Wrist *= Scale;
        Hand.PalmOffset *= Scale;
    }
    for (FEgoVaultPose& Pose : World.Poses)
    {
        Pose.Travel *= Scale;
        for (FVector& Point : Pose.Body) Point *= Scale;
    }
    return World;
}

FEgoVaultPose FEgoVaultAction::Sample(float T) const
{
    FEgoVaultPose R;
    if (Poses.IsEmpty() || Duration <= 0) return R;
    const float Index = FMath::Clamp(T / Duration, 0.f, 1.f) * (Poses.Num() - 1);
    const int32 A = FMath::FloorToInt(Index), B = FMath::Min(A + 1, Poses.Num() - 1);
    const float W = Index - A;
    R.Travel = FMath::Lerp(Poses[A].Travel, Poses[B].Travel, W);
    for (int32 I = 0; I < Poses[A].Body.Num(); ++I)
        R.Body.Add(FMath::Lerp(Poses[A].Body[I], Poses[B].Body[I], W));
    if(Poses[A].HandRotations.Num()==2 && Poses[B].HandRotations.Num()==2)
        for(int32 H=0;H<2;++H)R.HandRotations.Add(FQuat::Slerp(Poses[A].HandRotations[H],Poses[B].HandRotations[H],W).GetNormalized());
    return R;
}

int32 FEgoVaultAction::HandForSample(int32 SampleIndex) const
{
    for (int32 HandIndex = 0; HandIndex < Hands.Num(); ++HandIndex)
    {
        if (SampleIndex == ArmChains[HandIndex].Z || Hands[HandIndex].ContactSamples.Contains(SampleIndex))
            return HandIndex;
    }
    // Older profiles appended their finger samples after the two arm chains.
    if (SampleIndex >= 17 && Hands[0].ContactSamples.IsEmpty() && Hands[1].ContactSamples.IsEmpty())
        return BodyBones[SampleIndex].ToString().StartsWith(TEXT("left_")) ? 0 : 1;
    return INDEX_NONE;
}

TArray<FIntPoint> FEgoVaultAction::HandTipSweeps(int32 HandIndex) const
{
    const FEgoVaultHand& Hand = Hands[HandIndex];
    if (!Hand.FingertipSweeps.IsEmpty() || !Hand.ContactSamples.IsEmpty())
        return Hand.FingertipSweeps;
    TArray<FIntPoint> Legacy;
    for (int32 SampleIndex = 18; SampleIndex < BodyBones.Num(); ++SampleIndex)
    {
        const FString BoneName = BodyBones[SampleIndex].ToString();
        if (HandForSample(SampleIndex) == HandIndex && BoneName.EndsWith(TEXT("3")) &&
            BodyBones[SampleIndex - 1].ToString() == BoneName.LeftChop(1) + TEXT("1"))
            Legacy.Emplace(SampleIndex - 1, SampleIndex);
    }
    return Legacy;
}

bool FEgoVaultAction::IsValid() const
{
    if (!Animation || !Database || !FMath::IsFinite(Duration) || Duration < .3f || Duration > 5.f ||
        Hands.Num() != 2 || ArmChains.Num() != Hands.Num() || SoleSamples.IsEmpty() ||
        Poses.Num() < 30 || BodyBones.Num() != BodyRadii.Num() ||
        !FMath::IsFinite(ReferenceHeight) || ReferenceHeight < 30.f || ReferenceHeight > 180.f ||
        !FMath::IsFinite(MaxHeightAdjustment) || MaxHeightAdjustment < 0.f || MaxHeightAdjustment > 25.f ||
        !FMath::IsFinite(MaxLowerHeightAdjustment) || MaxLowerHeightAdjustment < 0.f || MaxLowerHeightAdjustment > 45.f ||
        !FMath::IsFinite(MinDistanceScale) || MinDistanceScale < .7f || MinDistanceScale > 1.f ||
        !FMath::IsFinite(MaxDistanceScale) || MaxDistanceScale < 1.f || MaxDistanceScale > 1.3f ||
        !FMath::IsFinite(MaxHandCorrection) || MaxHandCorrection <= 0.f || MaxHandCorrection > 25.f ||
        !FMath::IsFinite(MaxSupportLowering) || MaxSupportLowering<0.f || MaxSupportLowering>20.f ||
        !FMath::IsFinite(PalmClearance) || PalmClearance<0.f || PalmClearance>2.f ||
        !FMath::IsFinite(UnplantedHandClearance) || UnplantedHandClearance<0.f || UnplantedHandClearance>10.f) return false;
    for (int32 Foot : SoleSamples)
        if (!BodyBones.IsValidIndex(Foot)) return false;
    if (!Legs.IsEmpty() && Legs.Num() != 2) return false;
    for (const FEgoVaultLeg& Leg : Legs)
    {
        const auto& Chain = Leg.Chain;
        if (!BodyBones.IsValidIndex(Chain.X) || !BodyBones.IsValidIndex(Chain.Y) || !BodyBones.IsValidIndex(Chain.Z) ||
            Chain.X == Chain.Y || Chain.X == Chain.Z || Chain.Y == Chain.Z || Leg.FootSamples.IsEmpty()) return false;
        for (int32 Foot : Leg.FootSamples)
            if (!SoleSamples.Contains(Foot) || BodyBones[Foot] != BodyBones[Chain.Z]) return false;
    }
    for (const FIntVector& Arm : ArmChains)
        if (!BodyBones.IsValidIndex(Arm.X) || !BodyBones.IsValidIndex(Arm.Y) ||
            !BodyBones.IsValidIndex(Arm.Z) || Arm.X == Arm.Y || Arm.Y == Arm.Z || Arm.X == Arm.Z)
            return false;
    for (const FIntPoint& Sweep : BodySweeps)
        if (!BodyBones.IsValidIndex(Sweep.X) || !BodyBones.IsValidIndex(Sweep.Y) || Sweep.X == Sweep.Y)
            return false;
    for (const auto& H : Hands)
    {
        if (!(0 <= H.Enter && H.Enter < H.Plant && H.Plant <= H.Release && H.Release < H.Exit && H.Exit < Duration) ||
            H.Wrist.ContainsNaN() || H.Rotation.ContainsNaN() || H.PalmOffset.ContainsNaN()) return false;
        for (int32 SampleIndex : H.ContactSamples)
            if (!BodyBones.IsValidIndex(SampleIndex)) return false;
        for (const FIntPoint& Sweep : H.FingertipSweeps)
            if (!BodyBones.IsValidIndex(Sweep.X) || !BodyBones.IsValidIndex(Sweep.Y) || Sweep.X == Sweep.Y)
                return false;
    }
    for (const auto& P : Poses)
    {
        if (P.Travel.ContainsNaN() || P.Body.Num() != BodyBones.Num()) return false;
        for (const FVector& B : P.Body) if (B.ContainsNaN()) return false;
    }
    return true;
}
