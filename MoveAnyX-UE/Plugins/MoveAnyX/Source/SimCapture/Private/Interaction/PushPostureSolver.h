// Geometry-only planning for low physical push contacts. Units are centimetres.
#pragma once
#include "CoreMinimal.h"

namespace PushPosture
{
struct FGeometry
{
    FVector Pelvis, Pivot, Forward, Shoulder[2], Elbow[2], Wrist[2], Target[2];
    FVector Hip[2], Knee[2], Ankle[2], Head;
    FTransform BoxToComponent=FTransform::Identity;
    FVector BoxExtent=FVector::ZeroVector;
};
struct FBody { float Lean = 0, Drop = 0, Back = 0; };
struct FArm
{
    FVector Elbow = FVector::ZeroVector;
    FVector Pole = FVector::ZeroVector;
    float Bend = 180, Clearance = -100, Cost = 1.e8f;
    bool bReachable = false;
};
inline float PointSegment(const FVector& P, const FVector& A, const FVector& B)
{
    const FVector D = B - A;
    return FVector::Distance(P, A + D * FMath::Clamp(
        FVector::DotProduct(P-A,D) / FMath::Max(D.SizeSquared(), UE_SMALL_NUMBER), 0.0, 1.0));
}
inline FQuat Rotation(const FGeometry& G, const FBody& B)
{
    return FQuat(FVector::CrossProduct(FVector::UpVector, G.Forward).GetSafeNormal(),
        FMath::DegreesToRadians(B.Lean));
}
inline FVector Shift(const FGeometry& G, const FBody& B)
{
    return -G.Forward * B.Back - FVector::UpVector * B.Drop;
}
inline FVector UpperPoint(const FGeometry& G, const FBody& B, const FVector& P)
{
    return G.Pivot + Shift(G,B) + Rotation(G,B).RotateVector(P-G.Pivot);
}
inline float HeadClearance(const FGeometry& G, const FBody& B)
{
    if(G.BoxExtent.IsNearlyZero())return 1000.0f;
    const FVector P=G.BoxToComponent.InverseTransformPosition(UpperPoint(G,B,G.Head));
    const FVector D=P.GetAbs()-G.BoxExtent;
    const FVector Outside(FMath::Max(D.X,0.0),FMath::Max(D.Y,0.0),FMath::Max(D.Z,0.0));
    return Outside.Size()+FMath::Min(FMath::Max3(D.X,D.Y,D.Z),0.0)-12.0;
}
inline FArm Arm(const FGeometry& G, const FBody& B, int32 Side, const FVector& PreviousPole = FVector::ZeroVector)
{
    FArm Best;
    const FVector S = UpperPoint(G,B,G.Shoulder[Side]);
    const FVector W = G.Target[Side];
    const double Upper = FVector::Distance(G.Shoulder[Side],G.Elbow[Side]);
    const double Lower = FVector::Distance(G.Elbow[Side],G.Wrist[Side]);
    FVector Axis = W-S; const double Distance = Axis.Size();
    if (Distance >= Upper+Lower-0.1 || Distance <= FMath::Abs(Upper-Lower)+0.1 || !Axis.Normalize()) return Best;
    const double Along = (Upper*Upper-Lower*Lower+Distance*Distance)/(2*Distance);
    const double Radius = FMath::Sqrt(FMath::Max(0.0,Upper*Upper-Along*Along));
    FVector Down = -FVector::UpVector + Axis * Axis.Z;
    FVector Out = UpperPoint(G,B,G.Shoulder[Side])-UpperPoint(G,B,G.Shoulder[1-Side]);
    Out -= Axis * FVector::DotProduct(Out,Axis); Out.Normalize();
    if (!Down.Normalize()) Down=Out;
    FVector Source = Rotation(G,B).RotateVector(G.Elbow[Side]-G.Shoulder[Side]);
    Source -= Axis * FVector::DotProduct(Source,Axis); Source.Normalize();
    const FVector Pelvis = G.Pelvis+Shift(G,B);
    const FVector Chest = (UpperPoint(G,B,G.Shoulder[0])+UpperPoint(G,B,G.Shoulder[1]))*.5;
    const double TorsoRadius = FMath::Clamp(FVector::Distance(G.Shoulder[0],G.Shoulder[1])*.37,10.0,15.0);
    const FVector Poles[] = {Source, Down, (Down+Out*.25).GetSafeNormal(),
        (Down+Out*.5).GetSafeNormal(), (Down+Out).GetSafeNormal(), (Down+Out*2).GetSafeNormal(), Out};
    const auto Consider = [&](FVector Pole)
    {
        Pole -= Axis * FVector::DotProduct(Pole,Axis);
        if (!Pole.Normalize()) return;
        const FVector E = S+Axis*Along+Pole*Radius;
        const float Bend=FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(
            static_cast<float>((W-E).GetSafeNormal().Z),-1.0f,1.0f)));
        float Gap = 1000.0f;
        for (int32 Segment=0; Segment<2; ++Segment)
        {
            const FVector A=Segment==0 ? S : E, C=Segment==0 ? E : W;
            // Shoulder joins the torso: only its proximal attachment is exempt.
            for (int32 Sample=Segment==0 ? 2 : 0; Sample<=8; ++Sample)
            {
                const FVector P=FMath::Lerp(A,C,Sample/8.0f);
                Gap=FMath::Min(Gap,float(PointSegment(P,Pelvis,Chest)-TorsoRadius-3.2));
                for (int32 Leg=0;Leg<2;++Leg)
                    Gap=FMath::Min(Gap,PointSegment(P,G.Hip[Leg]+Shift(G,B),G.Knee[Leg])-10.0f);
            }
        }
        const float SourceChange=1.0f-FVector::DotProduct(Pole,Source);
        const float PreviousChange=PreviousPole.IsNearlyZero() ? 0.0f : 1.0f-FVector::DotProduct(Pole,PreviousPole);
        const float Cost=2.0f*FMath::Square(FMath::Max(0.0f,Bend-110.0f))
            +300.0f*FMath::Square(FMath::Max(0.0f,0.5f-Gap)) + 3*SourceChange + 8*PreviousChange;
        if(Cost<Best.Cost) Best={E,Pole,Bend,Gap,Cost,true};
    }
    ;
    // Include the previous solution itself, then refine on the continuous elbow
    // circle. Do not switch directly between a handful of bend directions.
    Consider(PreviousPole);
    for(const FVector& Pole : Poles) Consider(Pole);
    for(float Step : {10.f,3.f,1.f})
    {
        const FVector Centre=Best.Pole;
        Consider(FQuat(Axis,FMath::DegreesToRadians(Step)).RotateVector(Centre));
        Consider(FQuat(Axis,FMath::DegreesToRadians(-Step)).RotateVector(Centre));
    }
    return Best;
}
inline FBody Plan(const FGeometry& G, const FBody& Previous)
{
    // Warm-start from the last goal, including non-grid poses. The coarse
    // samples only provide seeds; the returned pose is refined continuously.
    FBody Best=Previous;
    float BestCost=1.e20f;
    const auto Consider=[&](FBody B)
    {
        B.Lean=FMath::Clamp(B.Lean,0.f,25.f);
        B.Drop=FMath::Clamp(B.Drop,0.f,8.f);
        B.Back=FMath::Clamp(B.Back,0.f,8.f);
        const float HeadGap=HeadClearance(G,B);
        if(HeadGap<2.0f)return;
        const FArm L=Arm(G,B,0), R=Arm(G,B,1);
        if(!L.bReachable || !R.bReachable)return;
        for(int32 Leg=0;Leg<2;++Leg)
        {
            const double Length=FVector::Distance(G.Hip[Leg],G.Knee[Leg])+FVector::Distance(G.Knee[Leg],G.Ankle[Leg]);
            if(FVector::Distance(G.Hip[Leg]+Shift(G,B),G.Ankle[Leg])>=Length)return;
        }
        const float Cost=L.Cost+R.Cost+.03f*B.Lean*B.Lean+.3f*B.Drop*B.Drop+.2f*B.Back*B.Back
            +.08f*FMath::Square(B.Lean-Previous.Lean)+.4f*FMath::Square(B.Drop-Previous.Drop)
            +.4f*FMath::Square(B.Back-Previous.Back)
            +20.f*FMath::Square(FMath::Max(0.f,5.f-HeadGap));
        if(Cost<BestCost){BestCost=Cost;Best=B;}
    };
    Consider(Previous);
    Consider({});
    for(float Lean : {0.f,5.f,10.f,15.f,20.f,25.f})
    for(float Drop : {0.f,4.f,8.f})
    for(float Back : {0.f,4.f,8.f}) Consider({Lean,Drop,Back});
    for(float Step : {2.f,1.f,.25f})
    for(int32 Axis=0;Axis<3;++Axis)
    {
        const FBody Centre=Best;
        for(float Sign : {-1.f,1.f})
        {
            FBody B=Centre;
            if(Axis==0)B.Lean+=Sign*Step;
            else if(Axis==1)B.Drop+=Sign*Step;
            else B.Back+=Sign*Step;
            Consider(B);
        }
    }
    // If this frame has no feasible candidate, keep the previous compensation;
    // returning a zero pose would abruptly straighten the torso.
    return Best;
}
}
