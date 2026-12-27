#include "ReplayFootGrounding.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "Dom/JsonObject.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"

namespace ReplayFootGroundingInternal
{
using FContact = FReplaySoleGeometry::FContact;

FVector SkinVertex(UPoseableMeshComponent* Mesh, FSkeletalMeshLODRenderData& LOD, int32 Vertex)
{
    TArray<FMatrix44f> Matrices;
    Mesh->CacheRefToLocalMatrices(Matrices);
    return Mesh->GetComponentTransform().TransformPosition(FVector(
        USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,Vertex,LOD,LOD.SkinWeightVertexBuffer,Matrices)));
}


// Use separated skin patches, not the ankle axis or the lowest toe alone.
// Longitudinal bands follow the foot in its own orientation through a turn.
struct FSoleProfile
{
    bool bValid=false;
    FVector Heel=FVector::ZeroVector, Front=FVector::ZeroVector;
    double HeelGap=0., FrontGap=0.;
    TArray<FVector> Points;
};
FSoleProfile SoleProfile(UPoseableMeshComponent* Mesh, FSkeletalMeshLODRenderData& LOD,
    const TArray<int32>& Vertices,const HumanoidRig::FLeg& Leg,const FContact& Floor)
{
    FSoleProfile P;
    if(!Floor.bValid||Vertices.IsEmpty()) return P;
    const FVector A=Mesh->GetSocketLocation(Leg.Ankle);
    const FVector Forward=(Mesh->GetSocketLocation(Leg.Foot)-A).GetSafeNormal();
    const auto& Ref=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton();
    const auto& RefPose=Ref.GetRefBonePose();
    const auto ReferencePosition=[&](FName Name) {
        int32 B=Mesh->GetBoneIndex(Name); FTransform T=RefPose[B];
        while((B=Ref.GetParentIndex(B))!=INDEX_NONE) T=T*RefPose[B];
        return T.GetLocation();
    };
    const FVector RefA=ReferencePosition(Leg.Ankle);
    const FVector RefForward=(ReferencePosition(Leg.Foot)-RefA).GetSafeNormal();
    TArray<double> Projections;
    TArray<FMatrix44f> Matrices; Mesh->CacheRefToLocalMatrices(Matrices);
    double Min=TNumericLimits<double>::Max(),Max=-TNumericLimits<double>::Max();
    for(int32 V:Vertices)
    {
        const FVector W=Mesh->GetComponentTransform().TransformPosition(FVector(
            USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,V,LOD,LOD.SkinWeightVertexBuffer,Matrices)));
        P.Points.Add(W);const double X=FVector::DotProduct(FVector(LOD.StaticVertexBuffers.PositionVertexBuffer.VertexPosition(V))-RefA,RefForward);Projections.Add(X);Min=FMath::Min(Min,X);Max=FMath::Max(Max,X);
    }
    double H=TNumericLimits<double>::Max(),F=H;
    if(Max-Min<5.) return P;
    for(int32 I=0;I<P.Points.Num();++I)
    {
        const FVector& W=P.Points[I];
        const double T=(Projections[I]-Min)/(Max-Min);
        const double Gap=FVector::DotProduct(W-Floor.Floor,Floor.Normal);
        if(T<.28&&Gap<H) {H=Gap;P.Heel=W;}
        // Ball of foot, excluding the articulated distal toe tip.
        if(T>=.55&&T<=.85&&Gap<F) {F=Gap;P.Front=W;}
    }
    P.bValid=H<TNumericLimits<double>::Max()&&F<TNumericLimits<double>::Max();
    P.HeelGap=H;P.FrontGap=F;return P;
}

void SetWorldRotation(UPoseableMeshComponent* Mesh, const int32 Bone, const FQuat& Rotation)
{
    const int32 Parent = Cast<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton().GetParentIndex(Bone);
    const FQuat ParentWorld = Parent == INDEX_NONE ? Mesh->GetComponentQuat()
        : Mesh->GetSocketQuaternion(Mesh->GetBoneName(Parent));
    // Change rotations only: imported local translations and scales remain exact.
    Mesh->BoneSpaceTransforms[Bone].SetRotation((ParentWorld.Inverse() * Rotation).GetNormalized());
    Mesh->MarkRefreshTransformDirty();
    Mesh->RefreshBoneTransforms();
}

FVector2D LegReach(double Upper, double Lower, const TOptional<FVector2D>& KneeBounds)
{
    const auto DistanceAt = [Upper, Lower](double Flexion) {
        return FMath::Sqrt(FMath::Max(0., Upper * Upper + Lower * Lower +
            2. * Upper * Lower * FMath::Cos(FMath::DegreesToRadians(Flexion))));
    };
    return KneeBounds.IsSet()
        ? FVector2D(FMath::Max(.01, DistanceAt(KneeBounds->Y)), DistanceAt(KneeBounds->X))
        : FVector2D(FMath::Abs(Upper - Lower) + .01, Upper + Lower - .01);
}

void SolveHumanLeg(UPoseableMeshComponent* Mesh, const HumanoidRig::FLeg& Leg, const float Offset,
    const FVector& PlanarOffset, const TOptional<FVector2D>& KneeBounds={},
    const FVector& NavigationAxis=FVector::ZeroVector)
{
    const FName HipName = Leg.Hip;
    const FName KneeName = Leg.Knee;
    const FName AnkleName = Leg.Ankle;
    const int32 Hip = Mesh->GetBoneIndex(HipName), Knee = Mesh->GetBoneIndex(KneeName), Ankle = Mesh->GetBoneIndex(AnkleName);
    if (Hip == INDEX_NONE || Knee == INDEX_NONE || Ankle == INDEX_NONE) return;
    const FVector H = Mesh->GetSocketLocation(HipName), K = Mesh->GetSocketLocation(KneeName), A = Mesh->GetSocketLocation(AnkleName);
    const FQuat AnkleRotation = Mesh->GetSocketQuaternion(AnkleName);
    const double Upper = FVector::Distance(H, K), Lower = FVector::Distance(K, A);
    const FVector Requested = A + FVector(0, 0, Offset) + PlanarOffset;
    const FVector Axis = (Requested - H).GetSafeNormal();
    const FVector2D Reach = LegReach(Upper, Lower, KneeBounds);
    const double Distance = FMath::Clamp(FVector::Distance(H, Requested), Reach.X, Reach.Y);
    FVector Bend = ReplayHumanLegBend(H,K,A,Axis);
    if (!NavigationAxis.IsNearlyZero() && !Axis.IsNearlyZero())
    {
        // At extension the plane through the three joints is ill-conditioned.
        // Transport the calibrated flexion direction into the requested plane.
        // A positive lower-leg flexion points opposite to the knee pole.
        const FVector UpperAxis = (K-H).GetSafeNormal();
        const FQuat ParentWorld = Mesh->GetSocketQuaternion(Mesh->GetParentBone(KneeName));
        const FVector Flex = FVector::CrossProduct(ParentWorld.RotateVector(NavigationAxis), UpperAxis);
        const FVector Pole = FQuat::FindBetweenNormals(UpperAxis,Axis).RotateVector(-Flex.GetSafeNormal());
        if (!Pole.IsNearlyZero())
        {
            const double Confidence = FMath::SmoothStep(.005,.05,Bend.Size()/FMath::Max(.01,Upper));
            const FVector Raw = Bend.GetSafeNormal();
            const double Agreement = FMath::SmoothStep(0.,.5,FVector::DotProduct(Raw,Pole));
            Bend = FMath::Lerp(Pole,Raw,Confidence*Agreement);
        }
    }
    if (!Bend.Normalize()) return; // Preserve the authored bend side; no arbitrary knee flip.
    const double Along = (Upper * Upper - Lower * Lower + Distance * Distance) / (2.0 * Distance);
    const FVector NewK = H + Axis * Along + Bend * FMath::Sqrt(FMath::Max(0.0, Upper * Upper - Along * Along));
    const FVector NewA = H + Axis * Distance;
    SetWorldRotation(Mesh, Hip, FQuat::FindBetweenVectors(K - H, NewK - H) * Mesh->GetSocketQuaternion(HipName));
    const FVector CurrentK = Mesh->GetSocketLocation(KneeName), CurrentA = Mesh->GetSocketLocation(AnkleName);
    SetWorldRotation(Mesh, Knee, FQuat::FindBetweenVectors(CurrentA - CurrentK, NewA - CurrentK) * Mesh->GetSocketQuaternion(KneeName));
    SetWorldRotation(Mesh, Ankle, AnkleRotation);
}

void AddPoint(TSharedRef<FJsonObject> Json, const TCHAR* Key, const FVector& P)
{
    TArray<TSharedPtr<FJsonValue>> Values;
    for (const double V : {P.X, P.Y, P.Z}) Values.Add(MakeShared<FJsonValueNumber>(V));
    Json->SetArrayField(Key, Values);
}
}

bool FReplayFootGrounding::Supports(const USkeletalMesh& Asset)
{
    if (HumanoidRig::ResolveBone(Asset, TEXT("pelvis")).IsNone()) return false;
    for (bool bLeft : {true, false})
    {
        const auto Leg = HumanoidRig::ResolveLeg(Asset, bLeft);
        if (Leg.Hip.IsNone() || Leg.Knee.IsNone() || Leg.Ankle.IsNone()
            || Leg.Foot.IsNone() || Leg.Ankle == Leg.Foot)
            return false;
    }
    return true;
}

void FReplayFootGrounding::RefreshCarryReadback(UPoseableMeshComponent* Mesh, TSharedRef<FJsonObject> Result)
{
    using namespace ReplayFootGroundingInternal;
    const TArray<TSharedPtr<FJsonValue>>* Feet = nullptr;
    if (!Result->TryGetArrayField(TEXT("feet"), Feet) || Feet->Num() != 2)
        return;
    if (Transport.Foot == INDEX_NONE)
    {
        // The first transport anchor belongs to the displayed pickup pose.
        // The next authored frame may already have moved away from it.
        Transport.bHasDisplayed = true;
        for (int32 Side = 0; Side < 2; ++Side)
        {
            const auto Foot = (*Feet)[Side]->AsObject();
            bool bGroundHit = false;
            Transport.bHasDisplayed &= Foot.IsValid()
                && Foot->TryGetBoolField(TEXT("after_ground_hit"), bGroundHit) && bGroundHit;
            Transport.Displayed[Side] = Mesh->GetSocketTransform(Legs[Side].Ankle, RTS_World);
        }
        return;
    }
    if (!Transport.bHasDisplayed)
        return;

    bool bAccepted = true;
    for (int32 Side=0; Side<2; ++Side)
    {
        Transport.Displayed[Side] = Mesh->GetSocketTransform(Legs[Side].Ankle, RTS_World);
        const auto Item = (*Feet)[Side]->AsObject().ToSharedRef();
        const FContact After = Soles.Measure(Mesh,Side);
        Item->SetBoolField(TEXT("after_ground_hit"),After.bValid);
        Item->SetNumberField(TEXT("after_gap_cm"),After.Gap);
        AddPoint(Item,TEXT("sole_after"),After.Sole);
        Soles.ReportSoleEnds(Mesh,Side,After,*Item);
        bAccepted &= After.bValid && After.Gap >= -.3;
        if (Side == Transport.Foot)
        {
            auto& LOD = CachedMesh->GetResourceForRendering()->LODRenderData[0];
            const int32 Vertex = Soles.Feet[Side].Vertices[Transport.Vertex];
            const FVector Actual = SkinVertex(Mesh, LOD, Vertex);
            const double Error = FVector::DistXY(Actual,Transport.Anchor);
            const auto Landing = Item->GetObjectField(TEXT("landing")).ToSharedRef();
            Landing->SetNumberField(TEXT("actual_contact_error_xy_cm"),Error);
            AddPoint(Landing,TEXT("actual_contact_world"),Actual);
            const auto Plant = Item->GetObjectField(TEXT("plant"));
            const bool bSatisfied = After.bValid && After.Gap >= -.3 && After.Gap <= 1. && Error <= .15;
            Plant->SetBoolField(TEXT("lock_satisfied"),bSatisfied);
            if (!bSatisfied)
                Plant->SetBoolField(TEXT("full_lock_applied"),false);
            bAccepted &= bSatisfied;
        }
    }
    Result->SetBoolField(TEXT("foot_lock_accepted"),bAccepted);
}

TSharedRef<FJsonObject> FReplayFootGrounding::Evaluate(UPoseableMeshComponent* Mesh, const bool bApply,
    const float DeltaSeconds, const bool bFreeMotion, const int32 PreferredSupport, const bool bCarryTransport,
    const bool bSettleSwing, const FReplayCarryStep* SwingStep, const FVector* AuthoredCarryAnkles)
{
    using namespace ReplayFootGroundingInternal;
    TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
    USkeletalMesh* Asset = Mesh ? Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()) : nullptr;
    FString GeometryError;
    if (!Soles.Prepare(Mesh, GeometryError))
    {
        Result->SetStringField(TEXT("error"), GeometryError);
        return Result;
    }
    auto& LOD = Asset->GetResourceForRendering()->LODRenderData[0];
    if (CachedMesh.Get() != Asset)
    {
        const FName Pelvis = HumanoidRig::ResolveBone(*Asset, TEXT("pelvis"));
        const HumanoidRig::FLeg ResolvedLegs[2] = {
            HumanoidRig::ResolveLeg(*Asset, true), HumanoidRig::ResolveLeg(*Asset, false)};
        for (int32 Foot = 0; Foot < 2; ++Foot)
        {
            const auto& Leg = ResolvedLegs[Foot];
            if (Pelvis.IsNone() || Leg.Hip.IsNone() || Leg.Knee.IsNone()
                || Leg.Ankle.IsNone() || Leg.Foot.IsNone() || Leg.Ankle == Leg.Foot)
            {
                Result->SetBoolField(TEXT("correction_supported"), false);
                Result->SetStringField(TEXT("error"), TEXT("Articulated foot grounding needs a pelvis, hip, knee, ankle and distinct forefoot"));
                return Result;
            }
        }
        PelvisBone = Pelvis;
        Legs[0] = ResolvedLegs[0];
        Legs[1] = ResolvedLegs[1];
        CachedMesh = Asset;
        Transport = FReplayTransportPivot();
        HumanBodyIK = FReplayHumanBodyIK();
        bHasFreeMotionRootHeight=false; FreeMotionRootHeight=0.;
        for(int32 I=0;I<2;++I) {PreviousRawFootVertices[I].Empty();bHasPreviousAppliedPose[I]=false;}
        bHasTurnHistory=false; bTurnReplant[0]=bTurnReplant[1]=false;
        for (int32 Foot = 0; Foot < 2; ++Foot)
        {
            VerticalOffsets[Foot] = 0;
            Plants[Foot].Reset(); Landings[Foot]=FLanding(); PlantVertices[Foot]=INDEX_NONE;
            bHasRawAnkleHeight[Foot]=false; PreviousRawAnkleHeight[Foot]=0.;
            bHasRawAnkleRotation[Foot]=false; PreviousRawAnkleRotation[Foot]=FQuat::Identity;
        }
    }
    FContact Before[2] = {Soles.Measure(Mesh, 0), Soles.Measure(Mesh, 1)};
    const bool bNavigationTransition = bApply && bEnableFootLock && PreferredSupport == INDEX_NONE
        && SwingStep && SwingStep->bNavigationContact;
    if (!bNavigationTransition || !bHasTurnHistory)
        NavigationSpeed[0]=NavigationSpeed[1]=0.;
    const bool bUsePriorTilt=bNavigationTransition && Transport.bHasDisplayed;
    FQuat PriorTilt[2]={FQuat::Identity,FQuat::Identity};
    if (bUsePriorTilt)
        for (int32 I=0; I<2; ++I) PriorTilt[I]=Transport.Displayed[I].GetRotation();
    if (PreferredSupport == INDEX_NONE)
        Transport = FReplayTransportPivot();
    if (bApply && bEnableFootLock && (PreferredSupport==0 || PreferredSupport==1)
        && Before[0].bValid && Before[1].bValid
        && !Soles.Feet[0].Vertices.IsEmpty() && !Soles.Feet[1].Vertices.IsEmpty())
    {
        TArray<FVector> Surface[2];
        FTransform Goals[2], RawAnkles[2];
        FVector Hips[2], Knees[2], Ankles[2];
        FVector2D ReachLimit[2];
        const bool bHandoff = Transport.Foot != PreferredSupport;
        const bool bReleasing = bHandoff && Transport.Foot != INDEX_NONE;
        TArray<FMatrix44f> Matrices;
        Mesh->CacheRefToLocalMatrices(Matrices);
        for (int32 I=0; I<2; ++I)
        {
            RawAnkles[I] = Mesh->GetSocketTransform(Legs[I].Ankle, RTS_World);
            const FTransform& Ankle = RawAnkles[I];
            Hips[I] = Mesh->GetSocketLocation(Legs[I].Hip);
            Knees[I] = Mesh->GetSocketLocation(Legs[I].Knee);
            Ankles[I] = Ankle.GetLocation();
            ReachLimit[I] = LegReach(FVector::Distance(Hips[I], Knees[I]),
                FVector::Distance(Knees[I], Ankles[I]), CarryKneeBounds[I]);
            for (int32 Vertex : Soles.Feet[I].Vertices)
            {
                const FVector World = Mesh->GetComponentTransform().TransformPosition(FVector(
                    USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,Vertex,LOD,LOD.SkinWeightVertexBuffer,Matrices)));
                Surface[I].Add(Ankle.GetRotation().UnrotateVector(World-Ankle.GetLocation()));
            }
        }
        if (bCarryTransport)
            Transport.CheckCarryEntry(Hips, Knees, Ankles, DeltaSeconds, SwingStep);
        for (int32 I = 0; I < 2; ++I)
        {
            Goals[I] = Transport.Target(I, PreferredSupport, RawAnkles[I], Surface[I], Soles.Feet[I].LocalUp, Before[I].Floor,
                Before[I].Normal, Mesh->GetOwner()->GetActorQuat(), DeltaSeconds,bSettleSwing,SwingStep,bCarryTransport,
                bReleasing,AuthoredCarryAnkles);
        }
        const int32 Swing = 1 - PreferredSupport;
        const bool bEnteringNavigation = SwingStep && SwingStep->bNavigationContact && !bReleasing;
        const double SwingFloorRoom = bCarryTransport && !bSettleSwing && (!bHandoff || bEnteringNavigation)
            ? FReplayTransportPivot::CarrySwingFloorRoom(Goals[Swing], Surface[Swing],
                Before[Swing].Floor, Before[Swing].Normal) : 0.;
        const FVector Shift = bCarryTransport
            ? Transport.CarryReachShift(Hips,Knees,Ankles,Goals,PreferredSupport,DeltaSeconds,SwingStep,
                ReachLimit,Before[Swing].Normal,SwingFloorRoom)
            : Transport.ReachShift(Hips,Knees,Ankles,Goals,PreferredSupport,DeltaSeconds);
        Transport.MovePelvis(Mesh,Mesh->GetBoneIndex(PelvisBone),Shift);
        AddPoint(Result,TEXT("transport_pelvis_shift_cm"),Shift);
        if (bCarryTransport)
            Result->SetNumberField(TEXT("transport_reach_demand_cm"),Transport.CarryReachDemand);
        if (bSettleSwing)
            Result->SetBoolField(TEXT("transport_swing_settling"),true);
        TArray<TSharedPtr<FJsonValue>> Feet;
        bool bAccepted = true;
        for (int32 I=0; I<2; ++I)
        {
            const FVector Delta=Goals[I].GetLocation()-Mesh->GetSocketLocation(Legs[I].Ankle);
            SolveHumanLeg(Mesh, Legs[I], Delta.Z, FVector(Delta.X,Delta.Y,0),
                bCarryTransport ? CarryKneeBounds[I] : TOptional<FVector2D>(),
                bCarryTransport && SwingStep && SwingStep->bNavigationContact
                    ? SwingStep->KneeAxisInParent[I] : FVector::ZeroVector);
            SetWorldRotation(Mesh, Mesh->GetBoneIndex(Legs[I].Ankle), Goals[I].GetRotation());
            auto After=Soles.Measure(Mesh,I);
            if (bCarryTransport && SwingStep && SwingStep->bNavigationContact
                && I==PreferredSupport && Transport.bMaterialPivot && After.bValid)
            {
                // Skinning can move a sole vertex relative to the ankle when
                // the shank rotates. Keep the original anchor and normal goal.
                const int32 SupportVertex = Soles.Feet[I].Vertices[Transport.Vertex];
                const FVector N = Before[I].Normal;
                const auto Residual = [&]() {
                    return FVector::VectorPlaneProject(Transport.Anchor - SkinVertex(Mesh,LOD,SupportVertex), N);
                };
                constexpr double Clearance = .15; // Same sole clearance as Target().
                const FVector Drift = Residual();
                const FVector Correction = (Drift + N * (Clearance - double(After.Gap)))
                    .GetClampedToMaxSize(.01 * ReachLimit[I].Y);
                if (!Drift.IsNearlyZero(UE_KINDA_SMALL_NUMBER))
                {
                    const auto PreviousPose = Mesh->BoneSpaceTransforms;
                    SolveHumanLeg(Mesh, Legs[I], Correction.Z, FVector(Correction.X,Correction.Y,0.),
                        CarryKneeBounds[I], SwingStep->KneeAxisInParent[I]);
                    const auto Refined = Soles.Measure(Mesh,I);
                    const auto ContactCost = [](const FVector& Tangent, double GapError) {
                        return Tangent.SizeSquared() + FMath::Square(GapError);
                    };
                    if (Refined.bValid && double(Refined.Gap) >= FMath::Min(double(After.Gap), .5*Clearance)
                        && ContactCost(Residual(),Refined.Gap-Clearance) < ContactCost(Drift,After.Gap-Clearance))
                        After = Refined;
                    else
                    {
                        Mesh->BoneSpaceTransforms = PreviousPose;
                        Mesh->MarkRefreshTransformDirty();
                        Mesh->RefreshBoneTransforms();
                    }
                }
            }
            Transport.Displayed[I]=Mesh->GetSocketTransform(Legs[I].Ankle, RTS_World);
            const bool bSupport=I==PreferredSupport;
            const FString Side=I?TEXT("right"):TEXT("left");
            auto Item=MakeShared<FJsonObject>();
            Item->SetStringField(TEXT("side"),Side);
            Item->SetBoolField(TEXT("ground_hit"),Before[I].bValid);
            Item->SetBoolField(TEXT("after_ground_hit"),After.bValid);
            Item->SetNumberField(TEXT("before_gap_cm"),Before[I].Gap);
            Item->SetNumberField(TEXT("after_gap_cm"),After.Gap);
            Soles.ReportSoleEnds(Mesh,I,After,*Item);
            AddPoint(Item,TEXT("floor"),Before[I].Floor);
            AddPoint(Item,TEXT("sole_before"),Before[I].Sole);
            AddPoint(Item,TEXT("sole_after"),After.Sole);
            auto Plant=MakeShared<FJsonObject>();
            auto Landing=MakeShared<FJsonObject>();
            const bool bPivot=bSupport && Transport.bMaterialPivot;
            const double PositionError=FVector::Dist(Transport.Displayed[I].GetLocation(),Goals[I].GetLocation());
            const int32 Vertex=bSupport?Soles.Feet[I].Vertices[Transport.Vertex]:INDEX_NONE;
            double Error=0.;
            if (bSupport)
            {
                const FVector Actual=SkinVertex(Mesh,LOD,Vertex);
                Error=FVector::DistXY(Actual,Transport.Anchor);
                Landing->SetNumberField(TEXT("actual_contact_error_xy_cm"),Error);
                Landing->SetNumberField(TEXT("candidate_contact_error_xy_cm"),Error);
                AddPoint(Landing,TEXT("actual_contact_world"),Actual);
                AddPoint(Landing,TEXT("contact_world"),Transport.Anchor);
            }
            const bool bSatisfied=bSupport && After.bValid && After.Gap<=1. && After.Gap>=-.3 && Error<=.15;
            bAccepted &= After.bValid && After.Gap>=-.3 && (!bSupport || bSatisfied);
            Landing->SetBoolField(TEXT("active"),bPivot);
            Landing->SetNumberField(TEXT("vertex"),Vertex);
            Landing->SetBoolField(TEXT("started_this_update"),bSupport && Transport.bNewMaterialAnchor);
            Plant->SetBoolField(TEXT("locked"),bSupport && !bPivot);
            Plant->SetBoolField(TEXT("lock_satisfied"),bSatisfied);
            Plant->SetBoolField(TEXT("full_lock_applied"),bSatisfied && !bPivot && PositionError<=.15);
            Plant->SetBoolField(TEXT("captured_this_update"),bSupport && bHandoff);
            Plant->SetNumberField(TEXT("position_error_cm"),PositionError);
            AddPoint(Plant,TEXT("anchor_position_world"),Goals[I].GetLocation());
            // Log the requested plant frame independently of the measured foot.
            const FQuat GoalRotation=Goals[I].GetRotation().GetNormalized();
            TArray<TSharedPtr<FJsonValue>> RotationValues;
            for (double Component : {GoalRotation.X,GoalRotation.Y,GoalRotation.Z,GoalRotation.W})
                RotationValues.Add(MakeShared<FJsonValueNumber>(Component));
            Plant->SetArrayField(TEXT("anchor_rotation_world"),RotationValues);
            Item->SetObjectField(TEXT("plant"),Plant);
            Item->SetObjectField(TEXT("landing"),Landing);
            Feet.Add(MakeShared<FJsonValueObject>(Item));
        }
        Transport.bHasDisplayed=true;
        Result->SetArrayField(TEXT("feet"),Feet);
        Result->SetBoolField(TEXT("applied"),true);
        Result->SetBoolField(TEXT("correction_supported"),true);
        Result->SetBoolField(TEXT("foot_lock_enabled"),true);
        Result->SetBoolField(TEXT("foot_lock_requested"),true);
        Result->SetStringField(TEXT("planned_support"),PreferredSupport ? TEXT("right") : TEXT("left"));
        Result->SetBoolField(TEXT("foot_lock_accepted"),bAccepted);
        return Result;
    }
    float LowGap = TNumericLimits<float>::Max();
    for (const FContact& Contact : Before) if (Contact.bValid) LowGap = FMath::Min(LowGap, Contact.Gap);
    Result->SetBoolField(TEXT("correction_supported"), true);
    Result->SetBoolField(TEXT("free_motion_adaptation"),bFreeMotion);
    if(bFreeMotion && bApply)
    {
        // Preserve the authored knee flexion: first share vertical alignment
        // across the body, then let the legs correct only the residual.
        const double Wanted=LowGap<6.f?FMath::Clamp(.15-double(LowGap),-3.5,3.5):0.;
        const double Step=FMath::Clamp(double(DeltaSeconds),0.,.1);
        const double Smooth=FMath::Lerp(FreeMotionRootHeight,Wanted,1.-FMath::Exp(-24.*Step));
        FreeMotionRootHeight=bHasFreeMotionRootHeight
            ?FreeMotionRootHeight+FMath::Clamp(Smooth-FreeMotionRootHeight,-45.*Step,45.*Step):Wanted;
        bHasFreeMotionRootHeight=true;
        const int32 Pelvis=Mesh->GetBoneIndex(PelvisBone);
        const int32 Parent=Asset->GetRefSkeleton().GetParentIndex(Pelvis);
        const FTransform ParentWorld=Parent==INDEX_NONE?Mesh->GetComponentTransform()
            :Mesh->GetSocketTransform(Mesh->GetBoneName(Parent),RTS_World);
        Mesh->BoneSpaceTransforms[Pelvis].AddToTranslation(ParentWorld.InverseTransformVector(FVector(0,0,FreeMotionRootHeight)));
        Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
        Before[0]=Soles.Measure(Mesh, 0); Before[1]=Soles.Measure(Mesh, 1);
        LowGap=TNumericLimits<float>::Max();
        for(const FContact& Contact:Before) if(Contact.bValid) LowGap=FMath::Min(LowGap,Contact.Gap);
    }
    Result->SetNumberField(TEXT("free_motion_root_height_cm"),bFreeMotion?FreeMotionRootHeight:0.);
    TMap<int32,FVector> RawFootVertices[2];
    if(bFreeMotion && bApply)
    {
        TArray<FMatrix44f> Matrices; Mesh->CacheRefToLocalMatrices(Matrices);
        for(int32 I=0;I<2;++I) for(int32 V:Soles.Feet[I].Vertices)
            RawFootVertices[I].Add(V,Mesh->GetComponentTransform().TransformPosition(FVector(
                USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,V,LOD,LOD.SkinWeightVertexBuffer,Matrices))));
    }
    const auto MaterialSpeed=[&](int32 Foot,int32 Vertex) {
        const FVector* A=RawFootVertices[Foot].Find(Vertex);
        const FVector* B=PreviousRawFootVertices[Foot].Find(Vertex);
        return A&&B&&DeltaSeconds>1.e-6f?FVector::DistXY(*A,*B)/double(DeltaSeconds):0.;
    };


    FTransform RawAnkle[2]; float RawAnkleSoleHeight[2]={}, RawToeDown[2]={};
    double RawAnkleVerticalRate[2]={0.,0.}, RawAnkleRotationStep[2]={0.,0.};
    for(int32 Foot=0;Foot<2;++Foot)
    {
        RawAnkle[Foot]=Mesh->GetSocketTransform(Legs[Foot].Ankle,RTS_World);
        RawAnkleSoleHeight[Foot]=RawAnkle[Foot].GetLocation().Z-Before[Foot].Sole.Z;
        // Mesh-local axes may include the SMPL import rotation. Measure actual
        // world-up ankle height above the traced floor, never local component Z.
        if(bApply && Before[Foot].bValid && DeltaSeconds>1.e-6f)
        {
            const double Height=RawAnkle[Foot].GetLocation().Z-Before[Foot].Floor.Z;
            RawAnkleVerticalRate[Foot]=bHasRawAnkleHeight[Foot]
                ?(Height-PreviousRawAnkleHeight[Foot])/FMath::Clamp(double(DeltaSeconds),.001,.1):0.;
            PreviousRawAnkleHeight[Foot]=Height; bHasRawAnkleHeight[Foot]=true;
            const FQuat RawQ=RawAnkle[Foot].GetRotation().GetNormalized();
            RawAnkleRotationStep[Foot]=bHasRawAnkleRotation[Foot]
                ?FMath::RadiansToDegrees(PreviousRawAnkleRotation[Foot].AngularDistance(RawQ)):0.;
            PreviousRawAnkleRotation[Foot]=RawQ; bHasRawAnkleRotation[Foot]=true;
        }
        const FVector Forward=(Mesh->GetSocketLocation(Legs[Foot].Foot)-RawAnkle[Foot].GetLocation()).GetSafeNormal();
        RawToeDown[Foot]=FMath::RadiansToDegrees(FMath::Asin(FMath::Clamp(-Forward.Z,-1.,1.)));
    }
    // Predict only local contact feasibility from observed final-input motion.
    // No replay look-ahead, route changes, or world-locked anchor relocation.
    FVector BodySide=Mesh->GetSocketLocation(Legs[0].Hip)-Mesh->GetSocketLocation(Legs[1].Hip);
    BodySide.Z=0.; const double HipWidth=BodySide.Size(); BodySide.Normalize();
    FVector RawVelocity[2]={FVector::ZeroVector,FVector::ZeroVector};
    double BodyYawRate=0.;
    if(bApply && DeltaSeconds>1.e-6f)
    {
        const double Step=FMath::Clamp(double(DeltaSeconds),.001,.1);
        if(bHasTurnHistory)
        {
            BodyYawRate=FMath::Atan2(FVector::CrossProduct(PreviousBodySide,BodySide).Z,
                FVector::DotProduct(PreviousBodySide,BodySide))/Step;
            for(int32 I=0;I<2;++I)
            {
                RawVelocity[I]=(RawAnkle[I].GetLocation()-PreviousRawAnkleWorld[I])/Step;
                RawVelocity[I].Z=0.; RawVelocity[I]=RawVelocity[I].GetClampedToMaxSize(120.);
            }
        }
        PreviousBodySide=BodySide; bHasTurnHistory=true;
        for(int32 I=0;I<2;++I) PreviousRawAnkleWorld[I]=RawAnkle[I].GetLocation();
    }
    const FVector FutureSide=FQuat(FVector::UpVector,FMath::Clamp(BodyYawRate,-double(PI),double(PI))*.18).RotateVector(BodySide);
    float WantedOffsets[2] = {};
    for (int32 Foot=0; Foot<2; ++Foot)
    {
        if (Before[Foot].bValid && bApply)
        {
            const float Gap=Before[Foot].Gap;
            const float RelativeHeight=FMath::Clamp((Gap-LowGap-1.f)/4.f,0.f,1.f);
            const float Support=1.f-RelativeHeight*RelativeHeight*(3.f-2.f*RelativeHeight);
            float& Wanted=WantedOffsets[Foot];
            if (Gap<.15f) Wanted=.15f-Gap;
            else if (LowGap<10.f) Wanted=(.15f-Gap)*Support;
            // Free gait is aligned by the shared body height. Pulling a moving
            // ankle down again overextends near-straight knees, then snaps back
            // when clearance changes. Keep only the penetration correction;
            // rolling/full support still uses its exact world contact target.
            if(bFreeMotion) Wanted=FMath::Max(0.f,Wanted);
            Wanted=FMath::Clamp(Wanted,-10.f,10.f);
            VerticalOffsets[Foot]=FMath::Lerp(VerticalOffsets[Foot],Wanted,1.f-FMath::Exp(-18.f*FMath::Clamp(DeltaSeconds,0.f,.1f)));
            // A smoothed downward correction may exceed this frame's clearance
            // even while the RAW foot is still above ground. Never carry that
            // previous-frame downward overshoot into the grounded pose/anchor.
            VerticalOffsets[Foot]=FMath::Max(VerticalOffsets[Foot],.15f-Gap);
        }
        else {VerticalOffsets[Foot]=0;}
    }

    // Finish the existing grounding solve first. Contact anchors are captured
    // from that final grounded pose, never from a floating raw ankle.
    for (int32 Foot=0;Foot<2;++Foot)
    {
        if (!Before[Foot].bValid || !bApply) continue;
        SolveHumanLeg(Mesh,Legs[Foot],VerticalOffsets[Foot],FVector::ZeroVector);
    }
    // In a walk-to-grasp or release, the authored ankle may translate while
    // the lowest toe stays near the floor. Use the moving footprint for
    // clearance, before any material point is offered to the plant solver.
    double NavigationLift[2]={}, NavigationCorrection[2]={};
    if (bNavigationTransition && Before[0].bValid && Before[1].bValid)
    {
        const double Step=FMath::Clamp(double(DeltaSeconds),.001,.1);
        for (int32 I=0; I<2; ++I)
            NavigationSpeed[I]=FMath::Lerp(NavigationSpeed[I],RawVelocity[I].Size(),1.-FMath::Exp(-22.*Step));
        for (int32 I=0; I<2; ++I)
        {
            const auto Ground=Soles.Measure(Mesh,I);
            if (!Ground.bValid || Ground.Normal.Z<.5) continue;
            const auto Patch=SoleProfile(Mesh,LOD,Soles.Feet[I].Vertices,Legs[I],Ground);
            if (!Patch.bValid) continue;
            const FTransform Ankle=Mesh->GetSocketTransform(Legs[I].Ankle,RTS_World);
            const FQuat Q=Ankle.GetRotation();
            FBox Bounds(ForceInit);
            for (const FVector& Point : Patch.Points)
                Bounds += Q.UnrotateVector(Point-Ankle.GetLocation());
            const double Span=Bounds.GetSize().Size();
            if (Span<=UE_SMALL_NUMBER) continue;
            // Relative speed rejects common root motion. At most one side
            // can request extra clearance. Preserve authored airborne arcs.
            const double Moving=FMath::SmoothStep(.18,1.25,(NavigationSpeed[I]-NavigationSpeed[1-I])/Span);
            const double Opposite=Plants[1-I].IsSupporting() ? 1.
                : 1.-FMath::SmoothStep(.035,.15,Before[1-I].Gap/Span);
            const double Free=(Plants[I].IsSupporting() || Landings[I].bActive) ? 0. : Moving*Opposite;
            const double Clearance=FMath::Max(double(Ground.Gap),.15+.105*Span*Free);
            const double Near=1.-FMath::SmoothStep(.10,.32,Ground.Gap/Span);
            if (Near<=0.) continue;
            const FQuat Flat=FReplayTransportPivot::Level(Q,Soles.Feet[I].LocalUp,Ground.Normal);
            const double Tilt=Flat.AngularDistance(Q);
            const double Budget=FMath::Atan2(.045*Span+Clearance,Span);
            const double Amount=Near*FMath::Max(0.,1.-Budget/FMath::Max(.001,Tilt));
            const FQuat Desired=FQuat::Slerp(Q,Flat,Amount).GetNormalized();
            const FQuat Prior=bUsePriorTilt ? PriorTilt[I] : Q;
            const double Angle=Prior.AngularDistance(Desired);
            const FQuat Rotation=FQuat::Slerp(Prior,Desired,FMath::Min(1.,
                FMath::DegreesToRadians(275.)*Step/FMath::Max(.001,Angle))).GetNormalized();
            const FQuat Change=(Rotation*Q.Inverse()).GetNormalized();
            double Lowest=TNumericLimits<double>::Max();
            for (const FVector& P : Patch.Points)
            {
                const FVector Rotated=Ankle.GetLocation()+Change.RotateVector(P-Ankle.GetLocation());
                Lowest=FMath::Min(Lowest,FVector::DotProduct(Rotated-Ground.Floor,Ground.Normal));
            }
            const double Height=(Clearance-Lowest)/Ground.Normal.Z;
            if (FMath::Abs(Height)<.01 && Q.AngularDistance(Rotation)<.001) continue;
            const auto SavedPose=Mesh->BoneSpaceTransforms;
            SolveHumanLeg(Mesh,Legs[I],Height,FVector::ZeroVector,{},SwingStep->KneeAxisInParent[I]);
            SetWorldRotation(Mesh,Mesh->GetBoneIndex(Legs[I].Ankle),Rotation);
            // A long, straight leg can run out of reach. Reject a change
            // that either penetrates or replaces a toe pivot with hovering.
            const auto Checked=Soles.Measure(Mesh,I);
            if (!Checked.bValid || Checked.Gap < FMath::Min(0.,double(Ground.Gap))
                || Checked.Gap > Clearance + .035*Span)
            {
                Mesh->BoneSpaceTransforms=SavedPose;
                Mesh->MarkRefreshTransformDirty();
                Mesh->RefreshBoneTransforms();
                continue;
            }
            NavigationLift[I]=Clearance-Ground.Gap;
            NavigationCorrection[I]=FMath::RadiansToDegrees(Q.AngularDistance(Rotation));
        }
    }
    const TArray<FTransform> GroundedPose=Mesh->BoneSpaceTransforms;
    const FContact GroundedContacts[2]={Soles.Measure(Mesh, 0),Soles.Measure(Mesh, 1)};
    FContact CheckedContacts[2]={GroundedContacts[0],GroundedContacts[1]};
    bool bRequested=false, bAccepted=true;
    bool AnchorRejected[2]={false,false}, LandingStarted[2]={false,false};
    bool LandingCancelled[2]={false,false}, LandingReadyRevoked[2]={false,false};
    bool AuthoredTakeoffRelease[2]={false,false};
    bool TurnReplantStarted[2]={false,false};
    double PredictedStepSeparation[2]={0.,0.}, TurnReplantLift[2]={0.,0.};
    FString LandingCancelReason[2];
    FString RollbackReason;
    TSharedPtr<FJsonObject> FullBody;
    FTransform FootTargets[2]; bool Locked[2]={}; double ContactWeights[2]={};
    double LandingContactError[2]={0.,0.};
    bool LandingAngleLimited[2]={false,false};
    double LandingAngleBudget[2]={0.,0.}, LandingDesiredAngleStep[2]={0.,0.};
    const bool PreviousSupport[2]={Plants[0].IsSupporting()||Landings[0].bActive,Plants[1].IsSupporting()||Landings[1].bActive};
    // This release trajectory is opt-in for SMPL. Native G1 keeps its existing
    // contact policy, release durations, and constrained-joint solver.
    for(int32 I=0;I<2;++I) Plants[I].bPreserveAuthoredSwing=true;
    const auto SavedHuman=HumanBodyIK;
    const FReplayFootPlantLock SavedPlants[2]={Plants[0],Plants[1]};
    FReplayFootPlantLock ObservedPlants[2]={Plants[0],Plants[1]};
    const FLanding SavedLandings[2]={Landings[0],Landings[1]};
    const FQuat SavedToe[2]={CapturedToe[0],CapturedToe[1]};
    const int32 SavedVertices[2]={PlantVertices[0],PlantVertices[1]};
    const double Dt=FMath::Clamp(double(DeltaSeconds),0.,.1);
    if (bEnableFootLock && bApply && Before[0].bValid && Before[1].bValid)
    {
        for (int32 Foot=0;Foot<2;++Foot)
        {
            const FName Ankle = Legs[Foot].Ankle;
            FTransform Grounded=Mesh->GetSocketTransform(Ankle,RTS_World);
            const FTransform AuthoredSwing=Grounded;
            const FVector RawLocal=Mesh->GetComponentTransform().InverseTransformPosition(RawAnkle[Foot].GetLocation());
            // These copies always advance this frame's raw motion observations,
            // but cannot commit a NEW anchor. Use them if the pose is rejected.
            ObservedPlants[Foot].UpdatePose(Grounded,Before[Foot].Gap,Before[1-Foot].Gap,DeltaSeconds,
                PreviousSupport[1-Foot],&RawLocal,RawAnkleSoleHeight[Foot],RawToeDown[Foot],false,false,RawAnkleVerticalRate[Foot]>4.,&AuthoredSwing);
            const auto Motion=ObservedPlants[Foot].Status();
            const double ToeRate=Motion->GetNumberField(TEXT("raw_toe_down_velocity_degrees_s"));
            const double AnkleVerticalRate=RawAnkleVerticalRate[Foot];
            const FString Phase=Motion->GetStringField(TEXT("reason"));
            auto& Landing=Landings[Foot];
            // A support point captured before a sharp turn can move to the
            // contralateral side of the body while its world coordinates stay
            // exact. Check the prospective step corridor, not only foot reach.
            // End that support with a short raised recovery; never drag an anchor.
            const double Sign=Foot?-1.:1.;
            const FVector Source=RawAnkle[Foot].GetLocation();
            const FVector Other=RawAnkle[1-Foot].GetLocation();
            const double NaturalWidth=Sign*FVector::DotProduct(Source-Other,BodySide);
            const double TurnAngle=FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(
                FVector::DotProduct(BodySide,Landing.BodySideAtContact),-1.,1.)));
            const FVector PreviousContact=Landing.LastSolved.GetLocation();
            PredictedStepSeparation[Foot]=Sign*FVector::DotProduct(
                PreviousContact-Other-RawVelocity[1-Foot]*.18,FutureSide);
            const bool bContactCommitted=ObservedPlants[Foot].IsSupporting() || (Landing.bActive&&Landing.bReady);
            const bool bTurnConflict=bContactCommitted && !bTurnReplant[Foot] && !bTurnReplant[1-Foot]
                && !Landing.BodySideAtContact.IsNearlyZero() && TurnAngle>8.
                && FMath::Abs(BodyYawRate)>FMath::DegreesToRadians(10.)
                && NaturalWidth>HipWidth*.85 && PredictedStepSeparation[Foot]<HipWidth*.65
                && FVector::DistXY(PreviousContact,Source)>4. && Before[1-Foot].bValid && Before[1-Foot].Gap<3.;
            if(bTurnConflict)
            {
                Plants[Foot].ReleaseUnsettledContact(Landing.LastSolved,&AuthoredSwing);
                CapturedToe[Foot]=Landing.LastToeLocal; PlantVertices[Foot]=Landing.Vertex;
                Landing.bActive=false; Landing.bReady=false;
                LandingCancelled[Foot]=true; LandingCancelReason[Foot]=TEXT("turn_step_corridor");
                bTurnReplant[Foot]=true; TurnReplantStarted[Foot]=true;
            }
            // Whole-foot release uses the shared, confirmed authored-lift test.
            // A single small heel/ankle rebound is not a completed support phase.
            const bool bGroundedValid=GroundedContacts[Foot].bValid && GroundedContacts[Foot].Gap>=-.03f;
            const bool bNewContact=Phase==TEXT("confirming_contact")||Phase==TEXT("settling_contact");
            // A low toe is still leaving the floor while its heel and ankle
            // rise. Do not recapture it at a brief angular-speed minimum after
            // release; an incoming descending foot remains eligible.
            const bool bDepartingHeel=AnkleVerticalRate>2.
                && Motion->GetNumberField(TEXT("heel_height_rise_cm"))>.45
                && Motion->GetNumberField(TEXT("heel_angle_rise_degrees"))>3.;
            // The shared transport planner picks which new support to seek.
            // Keep an existing double stance and accept a real contact when the
            // preferred foot has no usable surface at the current phase.
            const bool bMayStart = PreferredSupport < 0 || PreferredSupport > 1 || Foot == PreferredSupport
                || SavedPlants[PreferredSupport].IsActive() || Landings[PreferredSupport].bActive
                || !Before[PreferredSupport].bValid || Before[PreferredSupport].Gap > .75f;
            if(bMayStart && !SavedPlants[Foot].IsActive() && !Landing.bActive && !bTurnReplant[Foot] && bNewContact && bGroundedValid
                && !bDepartingHeel && GroundedContacts[Foot].Gap<=.75f && AnkleVerticalRate<=18.
                && (!bFreeMotion || (!PreviousRawFootVertices[Foot].IsEmpty() && MaterialSpeed(Foot,GroundedContacts[Foot].Vertex)<=35.)))
            {
                Landing=FLanding(); Landing.bActive=true; LandingStarted[Foot]=true;
                Landing.BodySideAtContact=BodySide;
                Landing.Vertex=GroundedContacts[Foot].Vertex;
                Landing.ContactWorld=GroundedContacts[Foot].Sole;
                Landing.ContactWorld.Z=GroundedContacts[Foot].Floor.Z+.15;
                Landing.LastSolved=Grounded;
                Landing.StartGap=Before[Foot].Gap; Landing.StartToeDown=RawToeDown[Foot];
                Landing.StartAnkleSoleHeight=RawAnkleSoleHeight[Foot];
            }
            if(Landing.bActive)
            {
                if(!LandingStarted[Foot]) Landing.Seconds+=Dt;
                // Keep the original down-roll velocity: no wait, no synthetic
                // flat quaternion, and no frozen toe angle while landing.
                // Flatness is checked on the achieved sole below, not on noisy
                // source toe angular velocity. A settled foot is captured once.
                if(!bGroundedValid) Landing.bReady=false;
                const bool bTakingOff=Landing.Seconds>.04 && AnkleVerticalRate>4.
                    && Before[Foot].Gap-Landing.StartGap>1.2
                    && Motion->GetNumberField(TEXT("raw_gap_velocity_cm_s"))>4.;
                const bool bHeelLeaving=Landing.Seconds>.04 && AnkleVerticalRate>4.
                    && RawAnkleSoleHeight[Foot]-Landing.StartAnkleSoleHeight>.65
                    && RawToeDown[Foot]-Landing.StartToeDown>3. && ToeRate>18.;
                // A fast pass over the floor is swing, not a new rolling support.
                // Never use this test to unlock an established whole-foot plant.
                const bool bMovingAcrossGround=bFreeMotion && !Landing.bReady
                    && MaterialSpeed(Foot,Landing.Vertex)>70.;
                Landing.DepartingSeconds=(bTakingOff||bHeelLeaving||bMovingAcrossGround)?Landing.DepartingSeconds+Dt:0.;
                const bool bConfirmedDeparture=Landing.DepartingSeconds>=.04;
                if(bConfirmedDeparture || Landing.Seconds>.40)
                {
                    LandingCancelled[Foot]=true;
                    LandingCancelReason[Foot]=bMovingAcrossGround?TEXT("authored_horizontal_swing"):bHeelLeaving?TEXT("authored_heel_lift"):(bTakingOff?TEXT("authored_takeoff"):TEXT("settling_timeout"));
                    // A cancellation is an observation, not a trial capture. It
                    // remains cancelled even if the following IK is rejected.
                    // A failed trial may have displayed a different fallback.
                    // Recover from the pose actually shown, never a stale solve.
                    const bool bUseDisplayed=bFreeMotion && bHasPreviousAppliedPose[Foot];
                    Plants[Foot].ReleaseUnsettledContact(bUseDisplayed?PreviousAppliedAnkle[Foot]:Landing.LastSolved,&Grounded);
                    CapturedToe[Foot]=bUseDisplayed?PreviousAppliedToe[Foot]:Landing.LastToeLocal;
                    PlantVertices[Foot]=Landing.Vertex;
                    Landing.bActive=false; Landing.bReady=false;
                }
                else if(Landing.bReady)
                {
                    // This achieved flat contact is handed directly to the plant
                    // policy below, including when raw skin-gap noise disagrees.
                    Grounded=Landing.LastSolved;
                }
                else if(Landing.Vertex!=INDEX_NONE)
                {
                    // This frame is a new rolling pose, not the previously
                    // validated ready pose. Re-enable contact refinement and
                    // recompute readiness only after the final solve succeeds.
                    LandingReadyRevoked[Foot] |= Landing.bReady;
                    Landing.bReady=false;
                    // Human toes deform the skinned sole. Re-evaluate this SAME
                    // material point in the current authored pose; a constant
                    // rigid-foot offset (as used for G1) would drift here.
                    const FVector ContactNow=SkinVertex(Mesh,LOD,Landing.Vertex);
                    const auto Sole=SoleProfile(Mesh,LOD,Soles.Feet[Foot].Vertices,Legs[Foot],GroundedContacts[Foot]);
                    FQuat Roll=FQuat::Identity;
                    Landing.bRollSettled=true;
                    if(Sole.bValid && FMath::Abs(Sole.HeelGap-Sole.FrontGap)>.35 && !Motion->GetBoolField(TEXT("heel_lift_signal")))
                    {
                        // Lowest skin vertices can switch across the width of a
                        // patch. Their heights are useful; their connecting line
                        // must not change the roll axis from frame to frame.
                        const FVector Forward=Mesh->GetSocketLocation(Legs[Foot].Foot)-Grounded.GetLocation();
                        const FVector Tangent=FVector::VectorPlaneProject(Forward,GroundedContacts[Foot].Normal).GetSafeNormal();
                        const FVector Span=Sole.Front-Sole.Heel;
                        const double Along=FVector::DotProduct(Span,Tangent);
                        if(!Tangent.IsNearlyZero() && Along>5.)
                        {
                            const FVector Axis=FVector::CrossProduct(GroundedContacts[Foot].Normal,Tangent).GetSafeNormal();
                            const FQuat Required(Axis,FMath::Atan2(FVector::DotProduct(Span,GroundedContacts[Foot].Normal),Along));
                            const double Angle=FMath::RadiansToDegrees(Required.GetAngle());
                            // Start immediately, but ramp only the ADDED roll's
                            // speed instead of jumping straight to 120 deg/s.
                            // A falling residual follows the authored roll at once.
                            const double Desired=FMath::Min(Angle,35.);
                            const double Previous=Landing.HeelRollDegrees;
                            if(Desired>Previous)
                            {
                                // Limit acceleration of the correction, but do not subtract
                                // raw toe speed: that is not the achieved sole's roll speed
                                // and can hold the ankle too high around the contact pivot.
                                Landing.HeelRollSpeed=FMath::Min(120.,Landing.HeelRollSpeed+1200.*Dt);
                                Landing.HeelRollDegrees=FMath::Min(Desired,Previous+Landing.HeelRollSpeed*Dt);
                                Landing.HeelRollSpeed=Dt>1.e-6?(Landing.HeelRollDegrees-Previous)/Dt:0.;
                            }
                            else {Landing.HeelRollDegrees=Desired; Landing.HeelRollSpeed=0.;}
                            Landing.bRollSettled=Desired-Landing.HeelRollDegrees<.3;
                            if(Angle>1.e-5) Roll=FQuat::Slerp(FQuat::Identity,Required,Landing.HeelRollDegrees/Angle).GetNormalized();
                        }
                    }
                    else {Landing.HeelRollDegrees=0.; Landing.HeelRollSpeed=0.;}
                    // Limit the RESULTING ankle step, not a toe proxy or the
                    // correction scalar alone. A 4-degree extra correction must
                    // not stack onto an already fast authored landing. Preserve
                    // fast source turns; permit at least 60 deg/s of settling and
                    // at most 30 deg/s above this frame's authored ankle step.
                    // The first landing frame already uses the existing small
                    // correction-speed ramp; LastSolved is initialised there.
                    if(!LandingStarted[Foot])
                    {
                        const FQuat Desired=(Roll*Grounded.GetRotation()).GetNormalized();
                        const FQuat Previous=Landing.LastSolved.GetRotation().GetNormalized();
                        const double Step=FMath::RadiansToDegrees(Previous.AngularDistance(Desired));
                        const double Budget=FMath::Max(60.*Dt,RawAnkleRotationStep[Foot]+30.*Dt);
                        LandingAngleBudget[Foot]=Budget; LandingDesiredAngleStep[Foot]=Step;
                        if(Step>Budget && Step>1.e-5)
                        {
                            const FQuat Limited=FQuat::Slerp(Previous,Desired,Budget/Step).GetNormalized();
                            // Recompute BOTH rotation and translation around the
                            // same material contact. Limiting the quaternion only
                            // after Position is calculated would move the toe.
                            Roll=(Limited*Grounded.GetRotation().Inverse()).GetNormalized();
                            LandingAngleLimited[Foot]=true; Landing.bRollSettled=false;
                        }
                    }
                    const FVector Origin=Grounded.GetLocation();
                    FVector Position=Landing.ContactWorld-Roll.RotateVector(ContactNow-Origin);
                    // Account for the complete skinned foot, including bent toes.
                    double Lowest=TNumericLimits<double>::Max();
                    for(const FVector& W:Sole.Points)
                        Lowest=FMath::Min(Lowest,FVector::DotProduct(Position+Roll.RotateVector(W-Origin)-GroundedContacts[Foot].Floor,GroundedContacts[Foot].Normal));
                    if(Lowest<TNumericLimits<double>::Max())
                        Position.Z+=FMath::Max(0.,.15-Lowest)/GroundedContacts[Foot].Normal.Z;
                    Grounded.SetLocation(Position);
                    Grounded.SetRotation((Roll*Grounded.GetRotation()).GetNormalized());
                }
            }
            // A new plant must pass through the human landing stage. A foot
            // still too high to establish contact must not bypass that gate.
            const bool bReady=bGroundedValid && (Landing.bActive?(Landing.bReady&&Landing.DepartingSeconds<=0.):SavedPlants[Foot].IsActive());
            FootTargets[Foot]=Plants[Foot].UpdatePose(Grounded,Before[Foot].Gap,Before[1-Foot].Gap,DeltaSeconds,
                PreviousSupport[1-Foot],&RawLocal,RawAnkleSoleHeight[Foot],RawToeDown[Foot],bReady,Landing.bActive&&Landing.bReady&&Landing.DepartingSeconds<=0.,RawAnkleVerticalRate[Foot]>4.,&AuthoredSwing);
            if(LandingCancelled[Foot] || AuthoredTakeoffRelease[Foot])
                ObservedPlants[Foot]=Plants[Foot]; // Same advanced raw history AND cancellation/release clock.
            Locked[Foot]=Plants[Foot].IsSupporting();
            ContactWeights[Foot]=Plants[Foot].Status()->GetNumberField(TEXT("weight"));
            bRequested |= Plants[Foot].IsActive();
            if(Landing.bActive)
            {
                FootTargets[Foot]=Grounded;
                // Hard contact reachability during the roll, but report it as
                // settling, not as an immutable whole-foot lock.
                Locked[Foot]=true; bRequested=true;
            }
            const int32 Toe=Mesh->GetBoneIndex(Legs[Foot].Foot);
            if(bTurnReplant[Foot])
            {
                const auto Recovery=Plants[Foot].Status();
                if(Recovery->GetBoolField(TEXT("releasing")))
                {
                    const double U=FMath::Clamp(Recovery->GetNumberField(TEXT("release_seconds"))/
                        FMath::Max(.001,Recovery->GetNumberField(TEXT("release_duration_seconds"))),0.,1.);
                    // Zero lift and zero added velocity at both endpoints.
                    // A visible short step, rather than a floor-level sliding reset.
                    TurnReplantLift[Foot]=2.5*16.*U*U*(1.-U)*(1.-U);
                    FootTargets[Foot].AddToTranslation(FVector(0,0,TurnReplantLift[Foot]));
                    bRequested=true;
                }
                else bTurnReplant[Foot]=false;
            }
            if(Plants[Foot].bCapturedThisUpdate)
            {
                PlantVertices[Foot]=Landing.bActive?Landing.Vertex:GroundedContacts[Foot].Vertex;
                if(Toe!=INDEX_NONE) CapturedToe[Foot]=Landing.bActive&&Landing.bReady
                    ?Landing.LastToeLocal:GroundedPose[Toe].GetRotation();
            }
            if(Toe!=INDEX_NONE && Plants[Foot].IsActive() && (!Landing.bActive||Plants[Foot].bCapturedThisUpdate))
            {
                const double Weight=Plants[Foot].Status()->GetNumberField(TEXT("rotation_weight"));
                Mesh->BoneSpaceTransforms[Toe].SetRotation(FQuat::Slerp(GroundedPose[Toe].GetRotation(),CapturedToe[Foot],Weight).GetNormalized());
            }
        }
        Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
        const auto ContactPose=Mesh->BoneSpaceTransforms;
        if(bRequested || HumanBodyIK.bHasPrevious)
        {
            // Small refinements account for human skinning around the ankle.
            // Every trial starts from the same pose and wrist targets; neither
            // limb lengths nor accumulated solver history change within a frame.
            for(int32 Attempt=0;Attempt<3;++Attempt)
            {
                Mesh->BoneSpaceTransforms=ContactPose; Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
                HumanBodyIK=SavedHuman;
                FullBody=HumanBodyIK.Solve(Mesh,FootTargets,Locked,DeltaSeconds,ContactWeights,bFreeMotion);
                bAccepted=FullBody->GetBoolField(TEXT("applied"));
                bool bNeedsRefinement=false;
                for(int32 Foot=0;Foot<2;++Foot)
                {
                    CheckedContacts[Foot]=Soles.Measure(Mesh, Foot);
                    auto& Landing=Landings[Foot];
                    LandingContactError[Foot]=Landing.bActive&&Landing.Vertex!=INDEX_NONE
                        ?FVector::DistXY(SkinVertex(Mesh,LOD,Landing.Vertex),Landing.ContactWorld):0.;
                    if(!bAccepted) continue;
                    if(!CheckedContacts[Foot].bValid)
                    {
                        bAccepted=false; RollbackReason=TEXT("final_ground_trace_failed"); break;
                    }
                    if(Landing.bActive && !Landing.bReady && LandingContactError[Foot]>.03 && Attempt<2)
                    {
                        const FVector ActualContact=SkinVertex(Mesh,LOD,Landing.Vertex);
                        const FVector Delta=Landing.ContactWorld-ActualContact;
                        FootTargets[Foot].AddToTranslation(FVector(Delta.X,Delta.Y,0));
                        bNeedsRefinement=true;
                    }
                    if(CheckedContacts[Foot].Gap<-.03f)
                    {
                        if(!Plants[Foot].IsSupporting() && Attempt<2)
                        {
                            // A settling/releasing foot may gain the minimum
                            // clearance needed by its current authored shape.
                            FootTargets[Foot].AddToTranslation(FVector(0,0,.15f-CheckedContacts[Foot].Gap));
                            bNeedsRefinement=true;
                        }
                        else {bAccepted=false; RollbackReason=TEXT("final_sole_below_floor");}
                    }
                }
                if(!FullBody->GetBoolField(TEXT("applied")))
                    RollbackReason=FullBody->GetStringField(TEXT("error"));
                if(!bAccepted || !bNeedsRefinement || Attempt==2) break;
            }
            for(int32 Foot=0;Foot<2;++Foot)
            {
                if(CheckedContacts[Foot].bValid && CheckedContacts[Foot].Gap<-.03f)
                {bAccepted=false; RollbackReason=TEXT("final_sole_below_floor");}
                if(Landings[Foot].bActive && LandingContactError[Foot]>.15)
                {bAccepted=false; RollbackReason=TEXT("landing_material_point_not_reached");}
            }
            if(!bAccepted)
            {
                Mesh->BoneSpaceTransforms=GroundedPose; Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
                HumanBodyIK=SavedHuman;
                for(int32 Foot=0;Foot<2;++Foot)
                {
                    AnchorRejected[Foot]=Plants[Foot].bCapturedThisUpdate||LandingStarted[Foot];
                    Plants[Foot]=ObservedPlants[Foot];
                    const double ObservedSeconds=Landings[Foot].Seconds;
                    const double ObservedStable=Landings[Foot].StableSeconds;
                    if(!LandingCancelled[Foot])
                    {
                        Landings[Foot]=SavedLandings[Foot];
                        if(Landings[Foot].bActive)
                        {
                            Landings[Foot].Seconds=ObservedSeconds;
                            Landings[Foot].StableSeconds=ObservedStable;
                            if(LandingReadyRevoked[Foot]) Landings[Foot].bReady=false;
                        }
                        CapturedToe[Foot]=SavedToe[Foot]; PlantVertices[Foot]=SavedVertices[Foot];
                    }
                    // Cancelled landings deliberately keep inactive/!ready and
                    // their last ACCEPTED toe/vertex as the release origin. Never
                    // revive SavedLandings or the previous plant's toe here.
                }
                FullBody->SetBoolField(TEXT("final_pose_applied"),false);
            }
            else
            {
                for(int32 Foot=0;Foot<2;++Foot) if(Landings[Foot].bActive)
                {
                    auto& Landing=Landings[Foot];
                    const FName Ankle = Legs[Foot].Ankle;
                    Landing.LastSolved=Mesh->GetSocketTransform(Ankle,RTS_World);
                    const int32 Toe=Mesh->GetBoneIndex(Legs[Foot].Foot);
                    if(Toe!=INDEX_NONE) Landing.LastToeLocal=Mesh->BoneSpaceTransforms[Toe].GetRotation();
                    const auto Settled=SoleProfile(Mesh,LOD,Soles.Feet[Foot].Vertices,Legs[Foot],CheckedContacts[Foot]);
                    const bool bFlatContact=LandingContactError[Foot]<=.15
                        && CheckedContacts[Foot].bValid && CheckedContacts[Foot].Gap>=-.03f
                        && CheckedContacts[Foot].Gap<=.75f && Settled.bValid
                        && Settled.HeelGap<=.8 && Settled.FrontGap<=.8;
                    Landing.StableSeconds=bFlatContact?Landing.StableSeconds+Dt:0.;
                    Landing.bReady=Landing.StableSeconds>=.04;
                    if(Plants[Foot].IsSupporting()) Landing.bActive=false;
                }
                FullBody->SetBoolField(TEXT("final_pose_applied"),true);
            }
            Result->SetObjectField(TEXT("full_body"),FullBody);
        }
    }
    Result->SetStringField(TEXT("rollback_reason"),RollbackReason);
    TArray<TSharedPtr<FJsonValue>> Feet;
    for(int32 Foot=0;Foot<2;++Foot)
    {
        const FString Side=Foot?TEXT("right"):TEXT("left");
        const FContact After=Soles.Measure(Mesh, Foot);
        auto Item=MakeShared<FJsonObject>();
        Item->SetStringField(TEXT("side"),Side);
        const auto FinalSole=SoleProfile(Mesh,LOD,Soles.Feet[Foot].Vertices,Legs[Foot],After);
        if(!bApply && FinalSole.bValid)
        {
            // Calibration observes the actual rendered sole, before any IK.
            // Rotate its heel/ball line onto the queried floor and find the
            // ankle clearance required by ALL sampled sole vertices.
            const FVector Direction=(FinalSole.Front-FinalSole.Heel).GetSafeNormal();
            const FVector Flat=FVector::VectorPlaneProject(Direction,After.Normal).GetSafeNormal();
            if(!Flat.IsNearlyZero())
            {
                const FQuat Rotation=FQuat::FindBetweenNormals(Direction,Flat);
                const FVector Ankle=RawAnkle[Foot].GetLocation();
                double Lowest=TNumericLimits<double>::Max();
                for(const FVector& Point:FinalSole.Points)
                    Lowest=FMath::Min(Lowest,FVector::DotProduct(Rotation.RotateVector(Point-Ankle),After.Normal));
                Item->SetNumberField(TEXT("calibration_flat_ankle_clearance_cm"),.15-Lowest);
            }
        }
        Item->SetBoolField(TEXT("sole_profile_valid"),FinalSole.bValid);
        if(FinalSole.bValid)
        {
            Item->SetNumberField(TEXT("heel_gap_cm"),FinalSole.HeelGap);
            Item->SetNumberField(TEXT("forefoot_gap_cm"),FinalSole.FrontGap);
            AddPoint(Item,TEXT("heel_world"),FinalSole.Heel);
            AddPoint(Item,TEXT("forefoot_world"),FinalSole.Front);
        }
        Item->SetNumberField(TEXT("grounded_gap_cm"),GroundedContacts[Foot].Gap);
        Item->SetNumberField(TEXT("pre_reject_gap_cm"),CheckedContacts[Foot].Gap);
        Item->SetBoolField(TEXT("pre_reject_ground_hit"),CheckedContacts[Foot].bValid);
        Item->SetBoolField(TEXT("anchor_rejected"),AnchorRejected[Foot]);
        auto LandingStatus=MakeShared<FJsonObject>();
        const auto& Landing=Landings[Foot];
        LandingStatus->SetBoolField(TEXT("turn_replant_started"),TurnReplantStarted[Foot]);
        LandingStatus->SetBoolField(TEXT("turn_replant_active"),bTurnReplant[Foot]);
        LandingStatus->SetNumberField(TEXT("turn_replant_lift_cm"),TurnReplantLift[Foot]);
        LandingStatus->SetNumberField(TEXT("predicted_step_separation_cm"),PredictedStepSeparation[Foot]);
        LandingStatus->SetBoolField(TEXT("active"),Landing.bActive);
        LandingStatus->SetBoolField(TEXT("ready_for_full_plant"),Landing.bReady);
        LandingStatus->SetBoolField(TEXT("started_this_update"),LandingStarted[Foot]);
        LandingStatus->SetBoolField(TEXT("uses_authored_roll"),true);
        LandingStatus->SetBoolField(TEXT("final_angle_step_limited"),LandingAngleLimited[Foot]);
        LandingStatus->SetNumberField(TEXT("final_angle_budget_degrees"),LandingAngleBudget[Foot]);
        LandingStatus->SetNumberField(TEXT("desired_final_angle_step_degrees"),LandingDesiredAngleStep[Foot]);
        LandingStatus->SetNumberField(TEXT("raw_ankle_rotation_step_degrees"),RawAnkleRotationStep[Foot]);
        LandingStatus->SetNumberField(TEXT("extra_heel_roll_degrees"),Landing.HeelRollDegrees);
        LandingStatus->SetNumberField(TEXT("extra_heel_roll_speed_degrees_s"),Landing.HeelRollSpeed);
        LandingStatus->SetBoolField(TEXT("cancelled_this_update"),LandingCancelled[Foot]);
        LandingStatus->SetStringField(TEXT("cancel_reason"),LandingCancelReason[Foot]);
        LandingStatus->SetBoolField(TEXT("ready_revoked_this_update"),LandingReadyRevoked[Foot]);
        LandingStatus->SetBoolField(TEXT("authored_takeoff_release"),AuthoredTakeoffRelease[Foot]);
        LandingStatus->SetNumberField(TEXT("seconds"),Landing.Seconds);
        LandingStatus->SetNumberField(TEXT("stable_seconds"),Landing.StableSeconds);
        LandingStatus->SetNumberField(TEXT("vertex"),Landing.Vertex);
        LandingStatus->SetNumberField(TEXT("start_toe_down_degrees"),Landing.StartToeDown);
        LandingStatus->SetNumberField(TEXT("current_toe_down_degrees"),RawToeDown[Foot]);
        LandingStatus->SetNumberField(TEXT("raw_world_ankle_height_velocity_cm_s"),RawAnkleVerticalRate[Foot]);
        LandingStatus->SetNumberField(TEXT("candidate_contact_error_xy_cm"),LandingContactError[Foot]);
        AddPoint(LandingStatus,TEXT("contact_world"),Landing.ContactWorld);
        if(Landing.Vertex!=INDEX_NONE)
        {
            const FVector ActualContact=SkinVertex(Mesh,LOD,Landing.Vertex);
            AddPoint(LandingStatus,TEXT("actual_contact_world"),ActualContact);
            LandingStatus->SetNumberField(TEXT("actual_contact_error_xy_cm"),FVector::DistXY(ActualContact,Landing.ContactWorld));
        }
        if(bEnableFootLock && bApply && Before[0].bValid && Before[1].bValid)
        {
            AddPoint(LandingStatus,TEXT("target_ankle_world"),FootTargets[Foot].GetLocation());
            LandingStatus->SetNumberField(TEXT("target_vs_authored_angle_degrees"),FMath::RadiansToDegrees(
                FootTargets[Foot].GetRotation().AngularDistance(RawAnkle[Foot].GetRotation())));
            LandingStatus->SetNumberField(TEXT("authored_toe_down_velocity_degrees_s"),
                ObservedPlants[Foot].Status()->GetNumberField(TEXT("raw_toe_down_velocity_degrees_s")));
        }
        Item->SetObjectField(TEXT("landing"),LandingStatus);
        if(bEnableFootLock)
        {
            Plants[Foot].ReportSolve(Mesh->GetSocketTransform(Legs[Foot].Ankle,RTS_World));
            auto Status=Plants[Foot].Status();
            Status->SetBoolField(TEXT("full_lock_applied"),bAccepted && Plants[Foot].IsSupporting() && Status->GetBoolField(TEXT("lock_satisfied")));
            Item->SetObjectField(TEXT("plant"),Status);
            Item->SetNumberField(TEXT("plant_vertex"),PlantVertices[Foot]);
            if(PlantVertices[Foot]!=INDEX_NONE) AddPoint(Item,TEXT("plant_material_after"),SkinVertex(Mesh,LOD,PlantVertices[Foot]));
        }
        Item->SetBoolField(TEXT("ground_hit"),Before[Foot].bValid);
        Item->SetBoolField(TEXT("after_ground_hit"),After.bValid);
        if (bNavigationTransition)
        {
            Item->SetNumberField(TEXT("navigation_clearance_added_cm"),NavigationLift[Foot]);
            Item->SetNumberField(TEXT("navigation_level_degrees"),NavigationCorrection[Foot]);
        }
        Item->SetNumberField(TEXT("vertex_count"),Soles.Feet[Foot].Vertices.Num());
        Item->SetNumberField(TEXT("before_gap_cm"),Before[Foot].Gap);
        Item->SetNumberField(TEXT("after_gap_cm"),After.Gap);
        Item->SetNumberField(TEXT("requested_offset_cm"),WantedOffsets[Foot]);
        Item->SetNumberField(TEXT("applied_offset_cm"),VerticalOffsets[Foot]);
        AddPoint(Item,TEXT("sole_before"),Before[Foot].Sole);
        AddPoint(Item,TEXT("sole_after"),After.Sole);
        AddPoint(Item,TEXT("floor"),Before[Foot].Floor);
        if(bFreeMotion && bApply)
        {
            Item->SetNumberField(TEXT("raw_material_speed_cm_s"),MaterialSpeed(Foot,Before[Foot].Vertex));
            PreviousRawFootVertices[Foot]=MoveTemp(RawFootVertices[Foot]);
            PreviousAppliedAnkle[Foot]=Mesh->GetSocketTransform(Legs[Foot].Ankle,RTS_World);
            const int32 Toe=Mesh->GetBoneIndex(Legs[Foot].Foot);
            PreviousAppliedToe[Foot]=Mesh->BoneSpaceTransforms[Toe].GetRotation();
            bHasPreviousAppliedPose[Foot]=true;
        }
        Feet.Add(MakeShared<FJsonValueObject>(Item));
    }
    Result->SetBoolField(TEXT("foot_lock_enabled"),bEnableFootLock);
    Result->SetBoolField(TEXT("foot_lock_requested"),bRequested);
    Result->SetBoolField(TEXT("foot_lock_accepted"),bAccepted);
    Result->SetArrayField(TEXT("feet"),Feet);
    return Result;
}
