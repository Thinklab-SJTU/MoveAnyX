#include "EgoDropTypes.h"
FEgoVaultPose FEgoDropAction::Sample(float Time) const
{
    FEgoVaultPose R;if(Poses.IsEmpty() || Duration<=0)return R;
    const float Index=FMath::Clamp(Time/Duration,0.f,1.f)*(Poses.Num()-1);
    const int32 A=FMath::FloorToInt(Index),B=FMath::Min(A+1,Poses.Num()-1);
    R.Travel=FMath::Lerp(Poses[A].Travel,Poses[B].Travel,Index-A);
    for(int32 I=0;I<Poses[A].Body.Num();++I)R.Body.Add(FMath::Lerp(Poses[A].Body[I],Poses[B].Body[I],Index-A));
    return R;
}
bool FEgoDropAction::IsValid() const
{
    if(!(SupportHand.Enter<SupportHand.Plant && SupportHand.Plant<SupportHand.Release && SupportHand.Release<SupportHand.Exit &&
        SupportHand.Exit==ReleaseTime && TakeoffTime<ReleaseTime && ReleaseTime<LandingTime) ||
        WristRotations.Num()!=Poses.Num() || Bones.Num()<26 || !PalmNormal.IsNormalized() ||
        !FMath::IsFinite(ReleaseVelocityZ) || ReleaseVelocityZ>=0 || !FMath::IsFinite(PelvisHeight) ||
        !(MaxHandCorrection>0 && MaxHandCorrection<=25))return false;
    if(!Animation || !Database || !(TakeoffTime>0 && TakeoffTime<LandingTime && LandingTime<Duration && Duration<5) ||
       !FMath::IsFinite(ReferenceDrop) || ReferenceDrop<40 || ReferenceDrop>250 ||
       !FMath::IsFinite(LaunchHeight) || LaunchHeight<1 || LaunchHeight>80 ||
       !FMath::IsFinite(PreparationDistance) || PreparationDistance<0 || PreparationDistance>100 ||
       !FMath::IsFinite(FlightDistance) || FlightDistance<30 || FlightDistance>300 ||
       !(MinDropScale>=.5f && MinDropScale<=1 && MaxDropScale>=1 && MaxDropScale<=1.5f) ||
       Bones.Num()!=Radii.Num() || Bones.Num()<4 || Poses.Num()<30)return false;
    for(const auto& Q:WristRotations)if(Q.ContainsNaN() || !Q.IsNormalized())return false;
    for(float Radius:Radii)if(!FMath::IsFinite(Radius) || Radius<=0)return false;
    for(const auto& P:Poses){if(P.Travel.ContainsNaN() || P.Body.Num()!=Bones.Num())return false;for(const auto& B:P.Body)if(B.ContainsNaN())return false;}
    return true;
}
FQuat FEgoDropAction::WristRotation(float Time) const
{
    if(WristRotations.IsEmpty())return FQuat::Identity;
    const float Index=FMath::Clamp(Time/Duration,0.f,1.f)*(WristRotations.Num()-1);
    const int32 A=FMath::FloorToInt(Index),B=FMath::Min(A+1,WristRotations.Num()-1);
    return FQuat::Slerp(WristRotations[A],WristRotations[B],Index-A);
}
