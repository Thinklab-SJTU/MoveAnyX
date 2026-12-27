#include "ReplayHumanBodyIK.h"
#include "HumanoidRig.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Dom/JsonObject.h"

FVector ReplayHumanLegBend(const FVector& Hip,const FVector& Knee,
    const FVector& Ankle,const FVector& TargetAxis)
{
    const FVector AuthoredAxis=(Ankle-Hip).GetSafeNormal();
    const FVector AuthoredBend=FVector::VectorPlaneProject(Knee-Hip,AuthoredAxis);
    return FQuat::FindBetweenNormals(AuthoredAxis,TargetAxis).RotateVector(AuthoredBend);
}

namespace ReplayHumanBodyInternal
{
void HumanRefresh(UPoseableMeshComponent* Mesh)
{
    Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
}
void HumanWorldRotation(UPoseableMeshComponent* Mesh, int32 Bone, FQuat Rotation)
{
    const auto& Ref = Cast<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton();
    const int32 Parent = Ref.GetParentIndex(Bone);
    const FQuat ParentQ = Parent == INDEX_NONE ? Mesh->GetComponentQuat()
        : Mesh->GetSocketQuaternion(Mesh->GetBoneName(Parent));
    Mesh->BoneSpaceTransforms[Bone].SetRotation((ParentQ.Inverse()*Rotation).GetNormalized());
    HumanRefresh(Mesh);
}
bool HumanTwoBone(UPoseableMeshComponent* Mesh, const int32 Bones[3], const FTransform& Goal,
    FVector* PreviousAxis=nullptr,FVector* PreviousBend=nullptr)
{
    const FVector H=Mesh->GetSocketLocation(Mesh->GetBoneName(Bones[0]));
    const FVector K=Mesh->GetSocketLocation(Mesh->GetBoneName(Bones[1]));
    const FVector A=Mesh->GetSocketLocation(Mesh->GetBoneName(Bones[2]));
    const double U=FVector::Distance(H,K), L=FVector::Distance(K,A);
    const FVector D=Goal.GetLocation()-H; const double Reach=D.Size();
    if (Reach>U+L-.002 || Reach<FMath::Abs(U-L)+.002) return false;
    const FVector Axis=D/Reach;
    FVector Bend=K-H-Axis*FVector::DotProduct(K-H,Axis);
    if(PreviousAxis && PreviousBend)
    {
        Bend=ReplayHumanLegBend(H,K,A,Axis);
        const double Confidence=FMath::Clamp((Bend.Size()-.25)/1.75,0.,1.);
        FVector Remembered=PreviousBend->IsNearlyZero()?FVector::ZeroVector:
            FQuat::FindBetweenNormals(*PreviousAxis,Axis).RotateVector(*PreviousBend);
        Remembered=FVector::VectorPlaneProject(Remembered,Axis).GetSafeNormal();
        if(!Remembered.IsNearlyZero() && Confidence<1.)
            Bend=FMath::Lerp(Remembered,Bend.GetSafeNormal(),Confidence*Confidence*(3.-2.*Confidence));
    }
    if (!Bend.Normalize()) return false;
    if(PreviousAxis && PreviousBend) {*PreviousAxis=Axis; *PreviousBend=Bend;}
    const double Along=(U*U-L*L+Reach*Reach)/(2.*Reach);
    const FVector NewK=H+Axis*Along+Bend*FMath::Sqrt(FMath::Max(0.,U*U-Along*Along));
    HumanWorldRotation(Mesh,Bones[0],FQuat::FindBetweenVectors(K-H,NewK-H)*Mesh->GetSocketQuaternion(Mesh->GetBoneName(Bones[0])));
    const FVector CurrentK=Mesh->GetSocketLocation(Mesh->GetBoneName(Bones[1]));
    const FVector CurrentA=Mesh->GetSocketLocation(Mesh->GetBoneName(Bones[2]));
    HumanWorldRotation(Mesh,Bones[1],FQuat::FindBetweenVectors(CurrentA-CurrentK,Goal.GetLocation()-CurrentK)*Mesh->GetSocketQuaternion(Mesh->GetBoneName(Bones[1])));
    HumanWorldRotation(Mesh,Bones[2],Goal.GetRotation());
    return true;
}
void HumanVectorJson(TSharedRef<FJsonObject> J,const TCHAR* Key,FVector V)
{
    TArray<TSharedPtr<FJsonValue>> A;
    for(double X:{V.X,V.Y,V.Z}) A.Add(MakeShared<FJsonValueNumber>(X));
    J->SetArrayField(Key,A);
}
}

TSharedRef<FJsonObject> FReplayHumanBodyIK::Solve(UPoseableMeshComponent* Mesh,
    const FTransform FootTargets[2],const bool FootLocked[2],float DeltaSeconds,const double* ContactWeights,bool bPreserveAuthoredArms)
{
    using namespace ReplayHumanBodyInternal;
    auto Result=MakeShared<FJsonObject>();
    Result->SetStringField(TEXT("solver"),TEXT("SMPLX_world_foot_pose_fixed_length_body"));
    Result->SetBoolField(TEXT("applied"),false);
    Result->SetBoolField(TEXT("constraints_satisfied"),false);
    const auto* Asset = Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    if (!Asset) {Result->SetStringField(TEXT("error"), TEXT("No skeletal mesh")); return Result;}
    const auto Original=Mesh->BoneSpaceTransforms;
    const int32 ChainCount=bPreserveAuthoredArms?2:4;
    Result->SetBoolField(TEXT("hand_targets_required"),!bPreserveAuthoredArms);
    int32 Bones[4][3]; FVector Starts[4], Goals[4]; double Length[4];
    FTransform Targets[4];
    for(int32 C=0;C<ChainCount;++C)
    {
        const TCHAR* Parts[3]={C<2?TEXT("hip"):TEXT("shoulder"),C<2?TEXT("knee"):TEXT("elbow"),C<2?TEXT("ankle"):TEXT("wrist")};
        for(int32 I=0;I<3;++I)
        {
            Bones[C][I]=Mesh->GetBoneIndex(HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(C%2 == 0, Parts[I])));
            if(Bones[C][I]==INDEX_NONE) {Result->SetStringField(TEXT("error"),TEXT("Human limb mapping missing")); return Result;}
        }
        Starts[C]=Mesh->GetSocketLocation(Mesh->GetBoneName(Bones[C][0]));
        const FVector Knee=Mesh->GetSocketLocation(Mesh->GetBoneName(Bones[C][1]));
        const FVector End=Mesh->GetSocketLocation(Mesh->GetBoneName(Bones[C][2]));
        Length[C]=FVector::Distance(Starts[C],Knee)+FVector::Distance(Knee,End)-.01;
        Targets[C]=C<2?FootTargets[C]:Mesh->GetSocketTransform(Mesh->GetBoneName(Bones[C][2]),RTS_World);
        Goals[C]=Targets[C].GetLocation();
    }
    // Find a shared pelvis displacement inside all four fixed-length reach
    // balls. Never clip a planted foot toward the hip to disguise failure.
    const double Dt=FMath::Clamp(double(DeltaSeconds),.001,.1);
    const FVector Prev=bHasPrevious?PreviousRoot:FVector::ZeroVector;
    // Reachability is a hard constraint; smooth recovery is only a preference.
    // A per-frame root bound can make one failed frame permanently prevent
    // recovery when the animation continues to move the body forward.
    const FVector Lower(-8.,-8.,-3.);
    const FVector Upper(8.,8.,1.);
    const auto Bound=[&](FVector V){ for(int32 K=0;K<3;++K) V[K]=FMath::Clamp(V[K],Lower[K],Upper[K]); return V; };
    const FVector InitialRoot=Bound(Prev*FMath::Exp(-4.*Dt));
    FVector Root=InitialRoot;
    // A small preferred reach reserve avoids the straight-leg singularity.
    // It is a preference only: wrist poses and planted feet remain exact, and
    // the existing pelvis bounds/failure criteria are not enlarged.
    const auto ProjectRoot=[&](double Reserve)
    {
    Root=InitialRoot;
    for(int32 Iter=0;Iter<80;++Iter)
    {
        FVector Last=Root;
        for(int32 C=0;C<ChainCount;++C)
        {
            double Radius=Length[C];
            if(C<2)
            {
                const double Weight=FootLocked[C]?1.:(ContactWeights?FMath::Clamp(ContactWeights[C],0.,1.):0.);
                Radius-=Reserve*Weight;
            }
            if(C<2 && !FootLocked[C])
            {
                const double Weight=ContactWeights?FMath::Clamp(ContactWeights[C],0.,1.):0.;
                if(Weight<=1.e-6) continue;
                // At toe-off the same target remains reachable. Relax its root
                // constraint with the release blend instead of dropping it in
                // one frame and clipping the ankle toward the hip.
                Radius+=20.*(1.-Weight);
            }
            const FVector Centre=Goals[C]-Starts[C];
            const FVector Delta=Root-Centre; const double Distance=Delta.Size();
            if(Distance>Radius) Root=Centre+Delta*(Radius/Distance);
        }
        Root=Bound(Root);
        if(FVector::Distance(Root,Last)<1e-7) break;
    }
    };
    ProjectRoot(.45);
    double PreferredExcess=0.;
    for(int32 C=0;C<ChainCount;++C)
        if(C>=2 || FootLocked[C]) PreferredExcess=FMath::Max(PreferredExcess,FVector::Distance(Starts[C]+Root,Goals[C])-Length[C]);
    if(PreferredExcess>.002) ProjectRoot(0.);
    Result->SetNumberField(TEXT("preferred_leg_reach_reserve_cm"),PreferredExcess>.002?0.:.45);
    double Excess=0;
    for(int32 C=0;C<ChainCount;++C)
        if(C>=2 || FootLocked[C]) Excess=FMath::Max(Excess,FVector::Distance(Starts[C]+Root,Goals[C])-Length[C]);
    HumanVectorJson(Result,TEXT("root_xyz_cm"),Root);
    Result->SetNumberField(TEXT("reach_excess_cm"),Excess);
    if(Excess>.002) {Result->SetStringField(TEXT("error"),TEXT("Fixed foot/hand targets exceed bounded pelvis reach")); return Result;}
    const int32 Pelvis=Mesh->GetBoneIndex(HumanoidRig::ResolveBone(*Asset, TEXT("pelvis")));
    const auto& Ref=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton();
    const int32 Parent=Ref.GetParentIndex(Pelvis);
    const FTransform ParentWorld=Parent==INDEX_NONE?Mesh->GetComponentTransform():Mesh->GetSocketTransform(Mesh->GetBoneName(Parent),RTS_World);
    Mesh->BoneSpaceTransforms[Pelvis].AddToTranslation(ParentWorld.InverseTransformVector(Root));
    HumanRefresh(Mesh);
    bool Good=true; TArray<TSharedPtr<FJsonValue>> Feet,Hands;
    FVector KneeAxes[2]={PreviousKneeAxis[0],PreviousKneeAxis[1]};
    FVector KneeBends[2]={PreviousKneeBend[0],PreviousKneeBend[1]};
    for(int32 C=0;C<ChainCount;++C)
    {
        FTransform Effective=Targets[C];
        if(C<2 && !FootLocked[C])
        {
            const FVector Hip=Mesh->GetSocketLocation(Mesh->GetBoneName(Bones[C][0]));
            FVector Delta=Effective.GetLocation()-Hip;
            const double Weight=ContactWeights?FMath::Clamp(ContactWeights[C],0.,1.):0.;
            if(Weight>0. && Weight<1.)
            {
                // The old hard reach cap held a releasing knee almost straight
                // then bent it abruptly when its target became reachable. Use
                // a C1 soft reach limit, faded in from the release's exact start.
                // Radial shortening raises a foot below the hip, never pushes
                // it down through the floor. Full support never enters here.
                const double Distance=Delta.Size();
                const double Limit=Length[C]-.45, Span=.8, Start=Limit-Span;
                if(Distance>Start)
                {
                    const double Soft=Limit-Span*FMath::Exp(-(Distance-Start)/Span);
                    const double Reach=FMath::Lerp(Distance,Soft,1.-Weight);
                    Delta*=Reach/Distance;
                    Effective.SetLocation(Hip+Delta);
                }
            }
            // Swing recovery is a soft trajectory. Preserve its height where
            // reachable and shorten only the horizontal catch-up excursion.
            if(Delta.Size()>Length[C])
            {
                Delta.Z=FMath::Clamp(Delta.Z,-Length[C]+.01,Length[C]-.01);
                const double Radius=FMath::Sqrt(FMath::Max(0.,Length[C]*Length[C]-Delta.Z*Delta.Z));
                const double Horizontal=Delta.Size2D();
                if(Horizontal>Radius && Horizontal>1e-8) {Delta.X*=Radius/Horizontal; Delta.Y*=Radius/Horizontal;}
                Effective.SetLocation(Hip+Delta);
            }
        }
        // The arm solver and wrist constraints are unchanged. Only legs use
        // the transported bend plane; failed trials never commit its history.
        Good&=HumanTwoBone(Mesh,Bones[C],Effective,C<2?&KneeAxes[C]:nullptr,C<2?&KneeBends[C]:nullptr);
        const FTransform Actual=Mesh->GetSocketTransform(Mesh->GetBoneName(Bones[C][2]),RTS_World);
        const double Position=FVector::Distance(Actual.GetLocation(),Targets[C].GetLocation());
        const double Angle=FMath::RadiansToDegrees(Actual.GetRotation().AngularDistance(Targets[C].GetRotation()));
        auto Item=MakeShared<FJsonObject>();
        Item->SetNumberField(TEXT("target_residual_cm"),Position); Item->SetNumberField(TEXT("orientation_error_degrees"),Angle);
        Item->SetNumberField(TEXT("contact_weight"),C<2?(FootLocked[C]?1.:(ContactWeights?ContactWeights[C]:0.)):1.);
        Item->SetBoolField(TEXT("locked"),C<2&&FootLocked[C]); Item->SetBoolField(TEXT("lock_satisfied"),Position<.02&&Angle<.05);
        (C<2?Feet:Hands).Add(MakeShared<FJsonValueObject>(Item));
        if(C>=2 || FootLocked[C]) Good&=Position<.02&&Angle<.05;
    }
    Result->SetArrayField(TEXT("feet"),Feet); Result->SetArrayField(TEXT("hands"),Hands);
    if(!Good)
    {
        Mesh->BoneSpaceTransforms=Original; HumanRefresh(Mesh);
        Result->SetStringField(TEXT("error"),TEXT("Human fixed-length body solve failed; original pose retained")); return Result;
    }
    PreviousRoot=Root; bHasPrevious=true;
    for(int32 I=0;I<2;++I) {PreviousKneeAxis[I]=KneeAxes[I];PreviousKneeBend[I]=KneeBends[I];}
    Result->SetBoolField(TEXT("applied"),true); Result->SetBoolField(TEXT("constraints_satisfied"),true);
    return Result;
}
