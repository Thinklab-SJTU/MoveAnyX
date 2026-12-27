#include "ReplayMixamoStair.h"
#include "Animation/AnimSequence.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "Dom/JsonObject.h"

namespace
{
struct FPhase { bool Contact=false; float Swing=0,Remaining=0; };
FPhase Phase(UAnimSequence* Seq,FName Curve,float Time)
{
    FPhase P;const float Length=Seq->GetPlayLength(),Step=Length/256.f;
    auto Contact=[&](float T){return Seq->EvaluateCurveData(Curve,FAnimExtractContext(FMath::Fmod(T+Length*4,Length)),false)>=.5f;};
    P.Contact=Contact(Time);if(P.Contact)return P;
    float Before=Step,After=Step;
    while(Before<Length&&!Contact(Time-Before))Before+=Step;
    while(After<Length&&!Contact(Time+After))After+=Step;
    P.Swing=Before/(Before+After);P.Remaining=After;return P;
}
void Point(TSharedRef<FJsonObject> J,const TCHAR* Name,const FVector& P)
{
    TArray<TSharedPtr<FJsonValue>> A;for(double V:{P.X,P.Y,P.Z})A.Add(MakeShared<FJsonValueNumber>(V));J->SetArrayField(Name,A);
}
FVector SolePoint(const FTransform& T,const FVector& CmOffset){return T.GetLocation()+T.GetRotation().RotateVector(CmOffset);}
double RotationError(const FQuat& A,const FQuat& B){return FMath::RadiansToDegrees(A.AngularDistance(B));}
FTransform BlendPose(const FTransform& A,const FTransform& B,float W)
{
    return FTransform(FQuat::Slerp(A.GetRotation(),B.GetRotation(),W).GetNormalized(),FMath::Lerp(A.GetLocation(),B.GetLocation(),W));
}
void ShiftPelvis(UPoseableMeshComponent* Mesh,float Z,const FVector& Planar)
{
    auto T=Mesh->GetSocketTransform(TEXT("pelvis"),RTS_World);T.AddToTranslation(Planar+FVector(0,0,Z));
    Mesh->SetBoneTransformByName(TEXT("pelvis"),T,EBoneSpaces::WorldSpace);Mesh->RefreshBoneTransforms();
}
}
void FReplayMixamoStair::ObserveFlat(UPoseableMeshComponent* Mesh)
{
    if(!Mesh)return;
    LastVisible[0]=Mesh->GetSocketTransform(TEXT("left_ankle_roll_link"),RTS_World);
    LastVisible[1]=Mesh->GetSocketTransform(TEXT("right_ankle_roll_link"),RTS_World);bHasVisible=true;
    LastAcceptedPose=Mesh->BoneSpaceTransforms;LastAcceptedComponent=Mesh->GetComponentTransform();
}
TSharedRef<FJsonObject> FReplayMixamoStair::Evaluate(UPoseableMeshComponent* Mesh,UAnimSequence* Source,
    bool bStairMode,float SourceTime,const FVector& Velocity,float Dt,bool bApply,FReplayRobotFootGrounding& Flat)
{
    auto Out=MakeShared<FJsonObject>();Out->SetBoolField(TEXT("applied"),false);
    Out->SetStringField(TEXT("support_source"),TEXT("Mixamo_source_curve_timing_G1_terrain_footprints"));
    Out->SetBoolField(TEXT("uses_exported_smpl_corrections"),false);
    if(!Source||!Geometry.Initialize(Mesh)){Out->SetStringField(TEXT("error"),TEXT("Mixamo stair source or G1 sole geometry missing"));return Out;}
    if(!bApply)
    {
        const auto Pose=Mesh->BoneSpaceTransforms;auto Copy=*this;auto FlatCopy=Flat;
        auto Result=Copy.Evaluate(Mesh,Source,bStairMode,SourceTime,Velocity,Dt,true,FlatCopy);
        Mesh->BoneSpaceTransforms=Pose;Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
        Result->SetBoolField(TEXT("preview"),true);return Result;
    }
    Dt=FMath::Clamp(Dt,.001f,.1f);
    const auto Original=Mesh->BoneSpaceTransforms;
    const bool WasActive=bActive;
    const FFoot PreviousFeet[2]={Feet[0],Feet[1]};
    const float PreviousPelvisOffset=PelvisOffset;
    const float PreviousPelvisAdvance=PelvisAdvance;
    const FVector Pelvis=Mesh->GetSocketLocation(TEXT("pelvis"));
    FVector Forward=Velocity.GetSafeNormal2D();if(Forward.IsNearlyZero())Forward=LastHeading;else LastHeading=Forward;
    const float Speed=Velocity.Size2D(),HalfCycle=Source->GetPlayLength()*.5f;
    FTransform Raw[2];FVector Hips[2],ToeOffset[2];float Lengths[2];FPhase Phases[2];FQuat FlatRot[2];
    for(int32 I=0;I<2;++I)
    {
        const auto& C=Geometry.Solver.Chains[I];
        Raw[I]=Mesh->GetSocketTransform(Mesh->GetBoneName(C.Joints.Last().Bone),RTS_World);
        Hips[I]=Mesh->GetSocketLocation(Mesh->GetBoneName(C.Joints[0].Bone));
        const FVector Knee=Mesh->GetSocketLocation(Mesh->GetBoneName(C.Joints[3].Bone));
        Lengths[I]=(FVector::Distance(Hips[I],Knee)+FVector::Distance(Knee,Raw[I].GetLocation()))*.98f;
        Phases[I]=Phase(Source,I?TEXT("footplant_r"):TEXT("footplant_l"),SourceTime);
        if(bUseSourceGait&&bStairMode)
        {Phases[I].Contact=SourceGait[I].Contact;Phases[I].Swing=SourceGait[I].Swing;Phases[I].Remaining=SourceGait[I].Remaining;}
        FlatRot[I]=(Forward.Rotation().Quaternion()*Geometry.Reference[I]).GetNormalized();
        FVector Min(1.e8),Max(-1.e8);
        for(const auto& P:Geometry.Sole[I]){const FVector V=Geometry.Reference[I].RotateVector(P);Min=Min.ComponentMin(V);Max=Max.ComponentMax(V);}
        ContactOffset[I]=Geometry.Reference[I].UnrotateVector(FVector((Min.X+Max.X)*.5,(Min.Y+Max.Y)*.5,Min.Z));
        ToeOffset[I]=Geometry.Reference[I].UnrotateVector(FVector(Max.X,(Min.Y+Max.Y)*.5,Min.Z));
        Settings.FootHalfLength=FMath::Max(8.f,float((Max.X-Min.X)*.5));Settings.FootHalfWidth=FMath::Max(4.f,float((Max.Y-Min.Y)*.5));
    }
    const float MaxAdvance=FMath::Min(Lengths[0],Lengths[1])*.30f;
    // A shared leg-scaled envelope for planning and playback. The actual
    // correction is still the smallest one required by both current feet.
    const float HeightLower=-FMath::Min(Lengths[0],Lengths[1])*.40f;
    Settings.MaxStepHeight=25.f;Settings.EdgeMargin=1.5f;Settings.ScanDistance=90.f;
    auto Trace=[&](const FVector& P)
    {
        EgoStairs::FSurface S;FHitResult Hit;FCollisionQueryParams Q(SCENE_QUERY_STAT(MixamoG1Stair),true,Mesh->GetOwner());
        const FVector Start(P.X,P.Y,Pelvis.Z+25),End(P.X,P.Y,Pelvis.Z-130);
        if(Mesh->GetWorld()->LineTraceSingleByChannel(Hit,Start,End,ECC_Visibility,Q)&&Hit.ImpactNormal.Z>=Settings.MinNormalZ)
        {S.bValid=true;S.Point=Hit.ImpactPoint;S.Normal=Hit.ImpactNormal;S.Component=Hit.GetComponent();}return S;
    };
    auto OnSurface=[&](int32 I,const EgoStairs::FSurface& S)
    {return FTransform(FlatRot[I],S.Point-FlatRot[I].RotateVector(ContactOffset[I])+FVector(0,0,.12));};
    auto Nearest=[&](int32 I,const FVector& Desired,float PreferredZ)
    {
        EgoStairs::FSurface Best;double Cost=1.e30;
        for(float F:{0.f,-3.f,3.f,-6.f,6.f,-9.f,9.f,-12.f,12.f,-18.f,18.f})
        {
            auto S=Trace(Desired+Forward*F);++CandidateQueries;
            if(!S.bValid||FMath::Abs(S.Point.Z-PreferredZ)>Settings.MaxStepHeight||!EgoStairs::FootprintFits(S,Forward,Settings,Trace)){++RejectedCandidates;continue;}
            const double C=FMath::Square(F)+4.*FMath::Square(S.Point.Z-PreferredZ);
            if(C<Cost){Best=S;Cost=C;}
        }return Best;
    };
    if(!bActive)
    {
        bActive=true;bExiting=false;EntrySeconds=ExitSeconds=PelvisOffset=PelvisAdvance=0;Geometry.Solver.bHasPrevious=false;
        int32 First=Phases[1].Contact&&!Phases[0].Contact?1:0;
        for(int32 K=0;K<2;++K)
        {
            const int32 I=(First+K)%2;auto& F=Feet[I];F=FFoot();
            EntryFeet[I]=bHasVisible?LastVisible[I]:Raw[I];F.Start=F.Goal=EntryFeet[I];F.StartPhase=Phases[I].Swing;F.bEntrySwing=!Phases[I].Contact;
            const FVector Sole=SolePoint(EntryFeet[I],ContactOffset[I]);auto Under=Trace(Sole);
            auto S=Nearest(I,Sole,Under.bValid?float(Under.Point.Z):float(Sole.Z));
            if((Phases[I].Contact||K==0)&&S.bValid)
            {F.Anchor=F.Goal=OnSurface(I,S);F.bPlanted=true;F.Plan.Surface=S;F.Plan.bValid=true;}
        }
    }
    EntrySeconds+=Dt;
    if(!bStairMode&&!bExiting){bExiting=true;ExitSeconds=0;for(int32 I=0;I<2;++I)ExitFeet[I]=LastVisible[I];}
    if(bStairMode&&bExiting){bExiting=false;ExitSeconds=0;}
    if(!bExiting)
    {
        const int32 First=Phases[1].Contact&&!Phases[0].Contact?1:0;
        for(int32 K=0;K<2;++K)
        {
            const int32 I=(First+K)%2;auto& F=Feet[I];auto& Other=Feet[1-I];const auto P=Phases[I];
            if(F.bPlanted)
            {
                F.Goal=F.Anchor;
                // Keep the toe's world support through late source stance.
                // A small heel rise avoids rear-ankle dorsiflexion limits;
                // source liftoff timing is unchanged. Mixamo stairs only.
                if(bUseSourceGait&&P.Contact&&Other.bHasPlan&&Other.Plan.StepHeight<-Settings.MinStepHeight)
                {
                    const float Roll=18.f*EgoStairs::SmoothStep((Phases[1-I].Swing-.70f)/.30f);
                    F.SupportRollDegrees=FMath::Max(F.SupportRollDegrees,Roll);
                }
                if(F.SupportRollDegrees>0.f)
                {
                    const FVector Pivot=SolePoint(F.Anchor,ToeOffset[I]);
                    const FVector Side=FVector::CrossProduct(FVector::UpVector,Forward);
                    const FQuat R=(FQuat(Side,FMath::DegreesToRadians(F.SupportRollDegrees))*F.Anchor.GetRotation()).GetNormalized();
                    F.Goal=FTransform(R,Pivot-R.RotateVector(ToeOffset[I]));
                }
                if(!P.Contact&&Other.bPlanted&&EntrySeconds>.12f)
                {F.bPlanted=false;F.bHasPlan=false;F.DescentPreparationZ=0.f;F.bEntrySwing=false;F.bSourceGaitLanding=false;F.SupportRollDegrees=0.f;F.Start=LastVisible[I];F.StartPhase=P.Swing;}
            }
            if(!F.bPlanted&&!F.bHasPlan)
            {
                FVector Support=Other.bPlanted?SolePoint(Other.Anchor,ContactOffset[1-I]):SolePoint(Raw[I],ContactOffset[I]);
                auto Under=Trace(Support);if(Under.bValid)Support.Z=Under.Point.Z;
                EgoStairs::FPlan Plan;
                if(bUseSourceGait)
                {
                    // The source owns foot identity, touchdown time and tread.
                    // Keep a full footprint on the chosen tread.
                    // Do not change the tread or insert an extra step.
                    const auto Tread=Trace(SourceGait[I].LandingProbe);
                    int32 FullFootprintCount=0;
                    if(Tread.bValid)
                    {
                        const float TravelTime=FMath::Min(P.Remaining,HalfCycle);

                        // Source probes are ankles, while FootprintFits uses a
                        // sole centre. Omitting this offset biases every robot
                        // ankle backwards even when the probe is unchanged.
                        const FVector SoleShift=FlatRot[I].RotateVector(ContactOffset[I]);
                        const float Drop=FMath::Clamp(float(Support.Z-Tread.Point.Z),0.f,Settings.MaxStepHeight);
                        // Forecast the body from terrain under its route, not from
                        // a transient capsule Z velocity. A foot can land below
                        // the platform before the body itself reaches the edge.
                        FVector Travel=FVector(Velocity.X,Velocity.Y,0)*TravelTime;
                        const auto BodyNow=Trace(Pelvis),BodyNext=Trace(Pelvis+Travel);
                        if(Drop>Settings.MinStepHeight&&BodyNow.bValid&&BodyNext.bValid)
                            Travel.Z=FMath::Clamp(BodyNext.Point.Z-BodyNow.Point.Z,-double(Drop),0.);
                        const FVector ContactHip=Hips[I]+Travel;
                        // Preserve existing ascending/platform landings. On descent
                        // the robot's reachable footprint need not copy the longer
                        // human step inside the same source-selected tread.
                        const FVector Center=Drop>Settings.MinStepHeight?
                            ContactHip+Forward*(Lengths[I]*.15f)+SoleShift:
                            Hips[I]+Forward*FVector::DotProduct(SourceGait[I].LandingProbe-Hips[I]+SoleShift,Forward);
                        double Best=1.e30;
                        const auto ConsiderLanding=[&](float D)
                        {
                            const auto S=Trace(Center+Forward*D);++CandidateQueries;
                            if(!S.bValid||FMath::Abs(S.Point.Z-Tread.Point.Z)>Settings.HeightTolerance||
                                !EgoStairs::FootprintFits(S,Forward,Settings,Trace))return;
                            ++FullFootprintCount;
                            const auto Goal=OnSurface(I,S);
                            for(float Advance=0.f;Advance<=(Drop>Settings.MinStepHeight?MaxAdvance:8.f);Advance+=2.f)
                            {
                                // Use the same envelope as playback; terrain descent
                                // is already in ContactHip, never counted twice.
                                float Lo=HeightLower-5.f,Hi=5.f;
                                if(!EgoStairs::ReachInterval(ContactHip+Forward*Advance,Goal.GetLocation(),Lengths[I],Lo,Hi)||
                                    (Other.bPlanted&&!EgoStairs::ReachInterval(Hips[1-I]+Travel+Forward*Advance,
                                        Other.Anchor.GetLocation(),Lengths[1-I],Lo,Hi)))continue;
                                const float Z=FMath::Clamp(0.f,Lo,Hi);
                                const FVector SupportEndHip=ContactHip+Velocity*HalfCycle;
                                const float Trailing=FMath::Max(0.f,float(FVector::DotProduct(SupportEndHip-Goal.GetLocation(),Forward))-Lengths[I]*.2f);
                                const double Cost=Drop>Settings.MinStepHeight?
                                    FMath::Square(Z)+.5f*FMath::Square(Advance)+FMath::Square(D)+.5f*FMath::Square(Trailing):
                                    .15f*FMath::Square(Z)+FMath::Square(Advance)+6.f*FMath::Square(D)+4.f*FMath::Square(Trailing);
                                if(Cost<Best)
                                {
                                    Best=Cost;Plan.bValid=true;Plan.Surface=S;
                                    Plan.StepHeight=S.Point.Z-Support.Z;Plan.StepDistance=FVector::DotProduct(S.Point-Support,Forward);
                                }
                            }
                        };
                        for(float D=-24.f;D<=24.f;D+=Settings.SampleSpacing)ConsiderLanding(D);
                        if(!Plan.bValid)
                        {
                            // Search around the actual source tread too. A valid band
                            // on a short tread can be narrower than the coarse grid.
                            const float SourceDistance=FVector::DotProduct(Tread.Point-Center,Forward);
                            for(float Offset=-24.f;Offset<=24.f;Offset+=.5f)
                                ConsiderLanding(SourceDistance+Offset);
                        }
                    }
                    F.bSourceGaitLanding=Plan.bValid;
                    if(!Plan.bValid)
                    {
                        Out->SetStringField(TEXT("error"),FString::Printf(
                            TEXT("No reachable G1 footprint on the source gait tread (%s foot, %d full-footprint candidates; tread Z %.1f cm, support Z %.1f cm, leg %.1f cm)"),
                            I?TEXT("right"):TEXT("left"),FullFootprintCount,Tread.Point.Z,Support.Z,Lengths[I]));
                        return Out;
                    }
                }
                else
                {
                const float Stride=FMath::Clamp(Speed*HalfCycle,22.f,45.f);
                Plan=EgoStairs::FFootPlacementPolicy::FindLanding(Support,Hips[I],Forward,Stride,Settings,Trace);++CandidateQueries;
                const FVector PredictedHip=Hips[I]+Velocity*FMath::Min(P.Remaining,HalfCycle);
                if(Plan.bValid)
                {
                    const auto Goal=OnSurface(I,Plan.Surface);float Lo=-18.f,Hi=4.f;
                    if(!EgoStairs::ReachInterval(PredictedHip,Goal.GetLocation(),Lengths[I],Lo,Hi)||Lo>Hi){Plan.bValid=false;++RejectedCandidates;}
                }
                if(!Plan.bValid)
                {
                    const FVector Desired=PredictedHip+Forward*FMath::Min(12.f,Stride*.4f);
                    auto S=Nearest(I,Desired,float(Support.Z));
                    if(S.bValid){Plan.bValid=true;Plan.Surface=S;Plan.StepHeight=S.Point.Z-Support.Z;Plan.StepDistance=FVector::DotProduct(S.Point-Support,Forward);}
                }
                }
                if(Plan.bValid)
                {
                    F.Plan=Plan;F.bHasPlan=true;F.DescentClearPhase=0.f;
                    if(Plan.StepHeight<-Settings.MinStepHeight)
                    {
                        const auto Landing=OnSurface(I,Plan.Surface);
                        // Find when the complete rigid sole has passed the upper
                        // edge along this fixed plan. Finish horizontal transfer
                        // before touchdown so descent has a continuous interval.
                        for(int32 Sample=0;Sample<=32;++Sample)
                        {
                            const float Phase=.65f*Sample/32.f;
                            const float Travel=EgoStairs::SmoothStep(Phase/.65f);
                            const FTransform Probe(FlatRot[I],FMath::Lerp(F.Start.GetLocation(),Landing.GetLocation(),Travel));
                            bool Clear=true;
                            for(const auto& V:Geometry.Sole[I])
                            {
                                const auto Surface=Trace(SolePoint(Probe,V));
                                if(Surface.bValid&&Surface.Point.Z>Plan.Surface.Point.Z+Settings.HeightTolerance){Clear=false;break;}
                            }
                            if(Clear){F.DescentClearPhase=Phase;break;}
                        }
                    }
                }
            }
            if(!F.bPlanted&&F.bHasPlan)
            {
                const auto Landing=OnSurface(I,F.Plan.Surface);
                const float Progress=P.Contact?1.f:FMath::Clamp((P.Swing-F.StartPhase)/FMath::Max(.03f,1.f-F.StartPhase),0.f,1.f);
                const bool Descending=F.Plan.StepHeight<-Settings.MinStepHeight;
                const float Travel=Descending?EgoStairs::SmoothStep(Progress/.65f):EgoStairs::SmoothStep((Progress-.10f)/.80f);
                F.Goal=BlendPose(F.Start,Landing,Travel);
                FVector Pos=F.Goal.GetLocation();
                // Entering stair mode may catch a foot already on its way down.
                // Finish that partial step; do not restart a full lift from zero.
                const bool EntryLanding=F.bEntrySwing&&!Descending&&Landing.GetLocation().Z<=F.Start.GetLocation().Z+Settings.MinStepHeight;
                if(EntryLanding)
                    Pos.Z=FMath::Lerp(float(F.Start.GetLocation().Z),float(Landing.GetLocation().Z),EgoStairs::SmoothStep(Progress));
                else if(F.Plan.StepHeight<-Settings.MinStepHeight)
                {
                    // No fixed high peak or late drop on descent. The swept
                    // sole checks below supply only the clearance actually
                    // needed while leaving the upper tread.
                    const float Fall=EgoStairs::SmoothStep((Progress-F.DescentClearPhase)/FMath::Max(.1f,1.f-F.DescentClearPhase));
                    Pos.Z=FMath::Lerp(float(F.Start.GetLocation().Z),float(Landing.GetLocation().Z),Fall);
                }
                else
                {
                    const float Peak=FMath::Max(F.Start.GetLocation().Z,Landing.GetLocation().Z)+10.f;
                    Pos.Z=Progress<.45f?FMath::Lerp(float(F.Start.GetLocation().Z),Peak,EgoStairs::SmoothStep(Progress/.45f))
                        :FMath::Lerp(Peak,float(Landing.GetLocation().Z),EgoStairs::SmoothStep((Progress-.45f)/.55f));
                }
                // Only support is flat and fully locked. The airborne ankle can follow
                // its authored tilt, then level continuously before touchdown.
                const float AirTilt=Descending||EntryLanding?0.f:EgoStairs::SmoothStep(Progress/.20f)*
                    (1.f-EgoStairs::SmoothStep((Progress-.60f)/.40f));
                F.Goal.SetRotation(FQuat::Slerp(F.Goal.GetRotation(),Raw[I].GetRotation(),AirTilt).GetNormalized());
                F.Goal.SetLocation(Pos);
                // Account for the tilted toe/heel and the riser below each
                // sole sample, not just the plane under the ankle target.
                double Lift=0.;
                for(const auto& V:Geometry.Sole[I])
                {
                    const FVector W=SolePoint(F.Goal,V);const auto Ground=Trace(W);
                    if(Ground.bValid)Lift=FMath::Max(Lift,Ground.Point.Z+.12-W.Z);
                }
                F.Goal.AddToTranslation(FVector(0,0,Lift));
                if(P.Contact){F.Anchor=Landing;F.Goal=Landing;F.bPlanted=true;F.bHasPlan=false;F.SupportRollDegrees=0.f;++F.Contacts;}
            }
        }
    }
    else
    {
        ExitSeconds+=Dt;const float W=EgoStairs::SmoothStep(ExitSeconds/.3f);
        for(int32 I=0;I<2;++I)
        {
            auto Goal=BlendPose(ExitFeet[I],Raw[I],W);
            // A blend can carry the toe over a higher tread even when the
            // sole centre remains over the lower one.
            double Lift=0.;
            for(const auto& Vertex:Geometry.Sole[I])
            {
                const FVector PointOnSole=SolePoint(Goal,Vertex);
                const auto Surface=Trace(PointOnSole);
                if(Surface.bValid)Lift=FMath::Max(Lift,Surface.Point.Z+.12-PointOnSole.Z);
            }
            Goal.AddToTranslation(FVector(0,0,Lift));
            Feet[I].Goal=Goal;Feet[I].bPlanted=false;
        }
    }
    const float Entry=EgoStairs::SmoothStep(EntrySeconds/.16f);
    FTransform Goals[2];for(int32 I=0;I<2;++I)Goals[I]=BlendPose(EntryFeet[I],Feet[I].Goal,Entry);
    float TerrainDrop=0.f;
    if(bUseSourceGait&&!bExiting)for(int32 I=0;I<2;++I)
        if(Feet[I].bSourceGaitLanding)TerrainDrop=FMath::Max(TerrainDrop,-Feet[I].Plan.StepHeight);
    const bool SourceDescent=bUseSourceGait&&!bExiting&&TerrainDrop>Settings.MinStepHeight;
    float AdvanceTarget=0.f;
    if(SourceDescent)
    {
        const FVector Mid=(Goals[0].GetLocation()+Goals[1].GetLocation())*.5;
        const float Preferred=FMath::Clamp(float(FVector::DotProduct(Mid-Pelvis,Forward)),0.f,MaxAdvance);
        double Best=1.e30;
        for(float A=0.f;A<=MaxAdvance;A+=1.f)
        {
            float Lo=HeightLower-5.f,Hi=4.f;
            if(!EgoStairs::ReachInterval(Hips[0]+Forward*A,Goals[0].GetLocation(),Lengths[0],Lo,Hi)||
                !EgoStairs::ReachInterval(Hips[1]+Forward*A,Goals[1].GetLocation(),Lengths[1],Lo,Hi))continue;
            const float Z=FMath::Clamp(0.f,Lo,Hi);
            const double Cost=2.f*FMath::Square(Z)+FMath::Square(A-Preferred);
            if(Cost<Best){Best=Cost;AdvanceTarget=A;}
        }
    }
    PelvisAdvance=FMath::FInterpConstantTo(PelvisAdvance,AdvanceTarget,Dt,30.f);
    float Lower=HeightLower,Upper=4.f;
    // The descending swing must be reachable BEFORE contact; waiting for
    // bPlanted would ask the landing foot to stretch while the body stays high.
    for(int32 I=0;I<2;++I)EgoStairs::ReachInterval(Hips[I]+Forward*PelvisAdvance,Goals[I].GetLocation(),Lengths[I],Lower,Upper);
    float Desired=Lower<=Upper?FMath::Clamp(0.f,Lower,Upper):FMath::Clamp((Lower+Upper)*.5f,HeightLower,4.f);
    // The actual swing curve, both current feet and bounded native root
    // correction determine body height. Predicting the final landing height
    // here can crouch early against the high rear support and saturate its ankle.
    PelvisOffset=FMath::FInterpConstantTo(PelvisOffset,bExiting?0.f:Desired,Dt,40.f);
    ShiftPelvis(Mesh,PelvisOffset,Forward*PelvisAdvance);
    auto& Solver=Geometry.Solver;Solver.bStepTrajectory=true;
    // Stair transfer needs the hips to move over the two different tread
    // heights. Keep this bounded translation local to this adapter; native
    // joint limits and the small torso-angle budget remain unchanged.
    Solver.StepRootPlanarLimitCm=8.;
    for(int32 I=0;I<2;++I)
    {
        const float Progress=Phases[I].Contact?1.f:FMath::Clamp((Phases[I].Swing-Feet[I].StartPhase)/FMath::Max(.03f,1.f-Feet[I].StartPhase),0.f,1.f);
        const auto Ground=Trace(SolePoint(Goals[I],ContactOffset[I]));
        double GoalGap=1.e30;
        if(Ground.bValid)for(const auto& V:Geometry.Sole[I])GoalGap=FMath::Min(GoalGap,SolePoint(Goals[I],V).Z-Ground.Point.Z);
        const bool Support=Feet[I].bPlanted||(bExiting&&GoalGap<1.);
        Solver.StepFootOrientationWeights[I]=Support?1.:bExiting?.10:
            FMath::Lerp(.04,1.,double(EgoStairs::SmoothStep((Progress-.72f)/.28f)));
        // An airborne trajectory is subordinate to the immutable support.
        // Restore full tracking as the actual contact approaches.
        Solver.StepFootPositionWeights[I]=Support?1.:bExiting?.5:
            FMath::Lerp(.35,1.,double(EgoStairs::SmoothStep((Progress-.90f)/.10f)));
    }
    // Previous[0] is the correction relative to this frame's prepared pelvis.
    // Adding the external height shift here could invert the solver's root
    // bounds (Lower > Upper) and undo precisely the reach compensation needed.
    // The external correction already has its own bounded speed.
    FVector XY[2],Floors[2],Normals[2];float Z[2],MinSoleOffsets[2];FQuat Rot[2];bool Track[2]={true,true};
    for(int32 I=0;I<2;++I)
    {
        const auto Current=Mesh->GetSocketTransform(Mesh->GetBoneName(Solver.Chains[I].Joints.Last().Bone),RTS_World);
        const FVector D=Goals[I].GetLocation()-Current.GetLocation();XY[I]=FVector(D.X,D.Y,0);Z[I]=D.Z;MinSoleOffsets[I]=-100;
        Rot[I]=Goals[I].GetRotation();auto S=Trace(SolePoint(Goals[I],ContactOffset[I]));
        Floors[I]=S.bValid?S.Point:FVector(0,0,Goals[I].GetLocation().Z-10);Normals[I]=FVector::UpVector;
    }
    const auto BeforeSolver=Solver;
    auto Solved=Solver.Solve(Mesh,Z,MinSoleOffsets,Dt,XY,Rot,Geometry.Sole,Floors,Normals,Track,false,nullptr,true);
    bool Accepted=Solved->GetBoolField(TEXT("applied"));
    if(Accepted)for(int32 I=0;I<2;++I)
    {
        const auto J=Solved->GetArrayField(TEXT("feet"))[I]->AsObject();
        // Contact is strict; an airborne endpoint may project slightly inside
        // its reachable workspace instead of rejecting a valid support pose.
        Accepted&=J->GetNumberField(TEXT("target_residual_cm"))<(Feet[I].bPlanted?.35:2.0)
            &&(!Feet[I].bPlanted||J->GetNumberField(TEXT("orientation_error_degrees"))<1.2)
            &&J->GetNumberField(TEXT("minimum_support_vertex_gap_cm"))>=-.15;
    }
    if(!Accepted)
    {
        Solver=BeforeSolver;Feet[0]=PreviousFeet[0];Feet[1]=PreviousFeet[1];PelvisOffset=PreviousPelvisOffset;PelvisAdvance=PreviousPelvisAdvance;
        EntrySeconds=FMath::Max(0.f,EntrySeconds-Dt);
        if(bExiting)ExitSeconds=FMath::Max(0.f,ExitSeconds-Dt);
        // A rejected first frame must reinitialize, not inherit foot state
        // or a held pose from the previous staircase.
        if(!WasActive)bActive=false;
        if(LastAcceptedPose.Num()==Original.Num())
        {
            Mesh->BoneSpaceTransforms=LastAcceptedPose;
            // Hold the last accepted WORLD pose if a live actor has moved.
            if(!LastAcceptedPose.IsEmpty())Mesh->BoneSpaceTransforms[0]=
                (LastAcceptedPose[0]*LastAcceptedComponent).GetRelativeTransform(Mesh->GetComponentTransform());
        }
        else Mesh->BoneSpaceTransforms=Original;
        Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
        Out->SetBoolField(TEXT("navigation_pause_required"),true);
        Out->SetBoolField(TEXT("retained_last_accepted_pose"),!LastAcceptedPose.IsEmpty());
        Out->SetStringField(TEXT("rejection"),TEXT("Native G1 stair goal residual/clearance exceeds acceptance"));
    }
    else
    {
        LastAcceptedPose=Mesh->BoneSpaceTransforms;LastAcceptedComponent=Mesh->GetComponentTransform();
        Out->SetBoolField(TEXT("navigation_pause_required"),false);
    }
    TArray<TSharedPtr<FJsonValue>> Reports;
    for(int32 I=0;I<2;++I)
    {
        auto F=MakeShared<FJsonObject>();auto P=MakeShared<FJsonObject>();
        const auto Actual=Mesh->GetSocketTransform(Mesh->GetBoneName(Solver.Chains[I].Joints.Last().Bone),RTS_World);
        double Gap=1.e30;
        for(const auto& V:Geometry.Sole[I]){const FVector World=SolePoint(Actual,V);const auto Surface=Trace(World);if(Surface.bValid)Gap=FMath::Min(Gap,World.Z-Surface.Point.Z);}
        const double Error=FVector::Distance(Actual.GetLocation(),Goals[I].GetLocation()),Angle=RotationError(Actual.GetRotation(),Goals[I].GetRotation());
        P->SetBoolField(TEXT("locked"),Feet[I].bPlanted&&Entry>=1&&!bExiting&&Feet[I].SupportRollDegrees<.01f);P->SetBoolField(TEXT("lock_satisfied"),Error<.35&&Angle<1.2);
        P->SetBoolField(TEXT("toe_support"),Feet[I].bPlanted&&Feet[I].SupportRollDegrees>=.01f);
        P->SetNumberField(TEXT("support_roll_degrees"),Feet[I].SupportRollDegrees);
        P->SetNumberField(TEXT("toe_anchor_error_cm"),FVector::Distance(SolePoint(Actual,ToeOffset[I]),SolePoint(Feet[I].Anchor,ToeOffset[I])));
        P->SetNumberField(TEXT("position_error_cm"),Error);P->SetNumberField(TEXT("orientation_error_degrees"),Angle);
        P->SetNumberField(TEXT("contact_count"),Feet[I].Contacts);Point(P,TEXT("anchor_world"),Feet[I].Anchor.GetLocation());
        F->SetObjectField(TEXT("plant"),P);F->SetNumberField(TEXT("after_gap_cm"),Gap);F->SetNumberField(TEXT("swing_phase"),Phases[I].Swing);
        F->SetBoolField(TEXT("source_contact"),Phases[I].Contact);Point(F,TEXT("target_world"),Goals[I].GetLocation());Point(F,TEXT("actual_world"),Actual.GetLocation());
        F->SetBoolField(TEXT("source_gait_landing"),Feet[I].bSourceGaitLanding);
        F->SetNumberField(TEXT("descent_clear_phase"),Feet[I].DescentClearPhase);
        F->SetBoolField(TEXT("entry_partial_swing"),Feet[I].bEntrySwing);
        F->SetNumberField(TEXT("planned_step_height_cm"),Feet[I].Plan.StepHeight);
        Point(F,TEXT("landing_surface_world"),Feet[I].Plan.Surface.Point);
        Reports.Add(MakeShared<FJsonValueObject>(F));LastVisible[I]=Actual;
    }
    bHasVisible=true;
    Out->SetBoolField(TEXT("source_gait_priority"),bUseSourceGait);
    Out->SetNumberField(TEXT("pelvis_forward_cm"),PelvisAdvance);
    Out->SetNumberField(TEXT("pelvis_desired_z_cm"),Desired);
    Point(Out,TEXT("raw_pelvis_world"),Pelvis);
    Out->SetObjectField(TEXT("stair_ik"),Solved);Out->SetArrayField(TEXT("feet"),Reports);Out->SetBoolField(TEXT("applied"),Accepted);
    Out->SetBoolField(TEXT("mixamo_stair_active"),true);Out->SetBoolField(TEXT("exiting_to_flat"),bExiting);
    Out->SetNumberField(TEXT("pelvis_reach_offset_cm"),PelvisOffset);Out->SetNumberField(TEXT("candidate_queries"),CandidateQueries);Out->SetNumberField(TEXT("rejected_candidates"),RejectedCandidates);
    if(Accepted&&bExiting&&ExitSeconds>=.3f)
    {
        const bool Lock=Flat.bEnableFootLock;Flat=FReplayRobotFootGrounding();Flat.bEnableFootLock=Lock;
        bActive=false;bExiting=false;Geometry.Solver.bHasPrevious=false;
    }
    return Out;
}
