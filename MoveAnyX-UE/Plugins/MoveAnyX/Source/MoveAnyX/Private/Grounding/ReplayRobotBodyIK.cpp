#include "ReplayRobotBodyIK.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Dom/JsonObject.h"

namespace
{
constexpr int32 BodyVariables = 32; // root Z + 12 leg + 14 arm + optional root XY/rotation
const TCHAR* ArmNames[7] = {TEXT("shoulder_pitch_link"),TEXT("shoulder_roll_link"),
    TEXT("shoulder_yaw_link"),TEXT("elbow_link"),TEXT("wrist_roll_link"),
    TEXT("wrist_pitch_link"),TEXT("wrist_yaw_link")};
const FVector ArmAxes[7] = {FVector(0,1,0),FVector(1,0,0),FVector(0,0,1),
    FVector(0,1,0),FVector(1,0,0),FVector(0,1,0),FVector(0,0,1)};
// Same local URDF/profile as ReplayRobotJointProfile; radians, never Euler bone axes.
const double ArmMin[2][7] = {{-3.0892,-1.5882,-2.618,-1.0472,-1.972222054,-1.614429558,-1.614429558},
    {-3.0892,-2.2515,-2.618,-1.0472,-1.972222054,-1.614429558,-1.614429558}};
const double ArmMax[2][7] = {{2.6704,2.2515,2.618,2.0944,1.972222054,1.614429558,1.614429558},
    {2.6704,1.5882,2.618,2.0944,1.972222054,1.614429558,1.614429558}};

FVector BodyRotationVector(FQuat Q)
{
    Q.Normalize(); if (Q.W<0) Q=Q*-1.;
    const FVector V(Q.X,Q.Y,Q.Z); const double S=V.Size();
    return S<1e-10 ? 2.*V : V*(2.*FMath::Atan2(S,Q.W)/S);
}

bool BodyLinearSolve(double A[BodyVariables][BodyVariables], double B[BodyVariables], double X[BodyVariables])
{
    for (int32 C=0; C<BodyVariables; ++C)
    {
        int32 Pivot=C;
        for (int32 R=C+1; R<BodyVariables; ++R) if (FMath::Abs(A[R][C])>FMath::Abs(A[Pivot][C])) Pivot=R;
        if (FMath::Abs(A[Pivot][C])<1e-12) return false;
        for (int32 K=C; K<BodyVariables; ++K) Swap(A[C][K],A[Pivot][K]);
        Swap(B[C],B[Pivot]); const double D=A[C][C];
        for (int32 K=C; K<BodyVariables; ++K) A[C][K]/=D;
        B[C]/=D;
        for (int32 R=0; R<BodyVariables; ++R)
        {
            if (R==C) continue; const double F=A[R][C];
            for (int32 K=C; K<BodyVariables; ++K) A[R][K]-=F*A[C][K];
            B[R]-=F*B[C];
        }
    }
    for (int32 I=0; I<BodyVariables; ++I) X[I]=B[I];
    return true;
}
}

bool FReplayRobotBodyIK::Initialize(UPoseableMeshComponent* Mesh)
{
    USkeletalMesh* Asset=Mesh ? Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()) : nullptr;
    if (!Asset) return false;
    if (CachedMesh.Get()==Asset) return ProfileError.IsEmpty();
    CachedMesh=Asset; ProfileError.Empty(); bHasPrevious=false;
    FReplayRobotJointProfile Legs;
    if (!Legs.Initialize(Mesh)) {ProfileError=Legs.ProfileError; return false;}
    for (int32 Side=0; Side<2; ++Side)
    {
        Chains[Side].Joints.Empty(); Chains[Side].Variable=1+6*Side;
        for (const auto& Joint:Legs.Joints[Side]) Chains[Side].Joints.Add(Joint);
    }
    const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
    const auto& Rest=Ref.GetRefBonePose();
    int32 Parent=Mesh->GetBoneIndex(TEXT("pelvis"));
    FQuat TorsoReference=Rest[Parent].GetRotation();
    for (FName Name:{FName(TEXT("waist_yaw_link")),FName(TEXT("waist_roll_link")),FName(TEXT("torso_link"))})
    {
        const int32 Bone=Mesh->GetBoneIndex(Name);
        if (Bone==INDEX_NONE || Ref.GetParentIndex(Bone)!=Parent)
        {ProfileError=TEXT("G1 torso hierarchy mismatch"); return false;}
        TorsoReference=(TorsoReference*Rest[Bone].GetRotation()).GetNormalized(); Parent=Bone;
    }
    for (int32 Side=0; Side<2; ++Side)
    {
        FChain& Chain=Chains[Side+2]; Chain.Joints.Empty(); Chain.Variable=13+7*Side;
        FQuat Reference=TorsoReference, Model=FQuat::Identity;
        int32 Last=Parent;
        for (int32 I=0; I<7; ++I)
        {
            FReplayRobotJointProfile::FJoint Joint;
            Joint.Bone=Mesh->GetBoneIndex(FName(*(FString(Side?TEXT("right_"):TEXT("left_"))+ArmNames[I])));
            if (Joint.Bone==INDEX_NONE || Ref.GetParentIndex(Joint.Bone)!=Last)
            {ProfileError=TEXT("G1 seven-joint arm hierarchy mismatch"); return false;}
            Joint.Rest=Rest[Joint.Bone].GetRotation(); Reference=(Reference*Joint.Rest).GetNormalized();
            const double Sign=Side?-1.:1.;
            const FQuat Origin=I==0 ? FQuat(FVector(0,0,1),-.00019159*Sign)*
                FQuat(FVector(0,1,0),.000054949)*FQuat(FVector(1,0,0),.27931*Sign) :
                (I==1 ? FQuat(FVector(1,0,0),-.27925*Sign) : FQuat::Identity);
            Model=(Model*Origin).GetNormalized(); const FVector Axis=Model.RotateVector(ArmAxes[I]);
            Joint.Axis=Reference.UnrotateVector(FVector(-Axis.X,Axis.Y,-Axis.Z)).GetSafeNormal();
            Joint.Min=ArmMin[Side][I]; Joint.Max=ArmMax[Side][I];
            Chain.Joints.Add(Joint); Last=Joint.Bone;
        }
    }
    return true;
}

FVector2D FReplayRobotBodyIK::JointRange(int32 Chain,const FReplayRobotJointProfile::FJoint& Joint) const
{
    if(Chain<2&&KneeBounds[Chain].IsSet()&&KneeBounds[Chain]->Key==Joint.Bone)
    {
        const auto& Range=KneeBounds[Chain]->Value;
        return {FMath::Max(Joint.Min,Range.X),FMath::Min(Joint.Max,Range.Y)};
    }
    return {Joint.Min,Joint.Max};
}

TSharedRef<FJsonObject> FReplayRobotBodyIK::Solve(UPoseableMeshComponent* Mesh,
    const float Offsets[2], const float MinimumOffsets[2], double DeltaSeconds, const FVector* PlanarOffsets, const FQuat* FootRotations, const TArray<FVector>* SoleCorners, const FVector* Floors, const FVector* Normals, const bool* LockedFeet, bool bAuthoredArmSeed, const double* ReleaseWeights, bool bPreserveAuthoredArms)
{
    TSharedRef<FJsonObject> Result=MakeShared<FJsonObject>();
    Result->SetStringField(TEXT("solver"),TEXT("G1_root_legs_hands_constrained_DLS"));
    Result->SetBoolField(TEXT("preserve_authored_arm_pose"),bPreserveAuthoredArms);
    Result->SetBoolField(TEXT("hand_targets_required"),!bPreserveAuthoredArms);
    Result->SetBoolField(TEXT("applied"),false);
    if (!Initialize(Mesh)) {Result->SetStringField(TEXT("error"),ProfileError); return Result;}
    const FReferenceSkeleton& Ref=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton();
    FTransform Local[4][7], Base[4], Targets[4], Original[4][7];
    double Initial[BodyVariables]={}, Q[BodyVariables]={}, Lower[BodyVariables], Upper[BodyVariables];
    double Prior[BodyVariables]={}, AxisError[4]={}, LimitError[4]={};
    bool ActiveChain[4]={true,true,true,true};
    bool FreeSwing[2]={false,false};
    const double Dt=FMath::Clamp(DeltaSeconds,.01,.1);
    // A small height envelope handles the longer stance reach after sole leveling.
    // Continuity is on the correction, not the changing authored joint angles.
    const FTransform RawPelvis=Mesh->GetSocketTransform(TEXT("pelvis"),RTS_World);
    const FVector Pivot=RawPelvis.GetLocation();
    const bool bPlantSolve=LockedFeet!=nullptr;
    const bool bRootPoseSolve=bPlantSolve||bContinueRootCorrection;
    constexpr double RootHeightSpeed=36.,RootPlanarSpeed=60.,RootAngularSpeed=1.5;
    const double RootMin=bStepTrajectory?-5.:(bRootPoseSolve?-8.:FMath::Clamp(SimpleRootHeightFloorCm,-8.,0.)), RootMax=bStepTrajectory?1.:(bRootPoseSolve?3.:1.);
    const double PrevRoot=bHasPrevious ? Previous[0] : 0.;
    Lower[0]=bHasPrevious?FMath::Max(RootMin,PrevRoot-RootHeightSpeed*Dt):RootMin; Upper[0]=bHasPrevious?FMath::Min(RootMax,PrevRoot+RootHeightSpeed*Dt):RootMax;
    Q[0]=Prior[0]=PrevRoot;
    for(int32 V=27;V<29;++V)
    {
        const double Prev=bHasPrevious?Previous[V]:0.;
        Q[V]=Prior[V]=bRootPoseSolve?Prev:0.;
        Lower[V]=bRootPoseSolve?FMath::Max(bStepTrajectory?-FMath::Clamp(StepRootPlanarLimitCm,0.,12.):-20.,Prev-RootPlanarSpeed*Dt):0.;
        Upper[V]=bRootPoseSolve?FMath::Min(bStepTrajectory?FMath::Clamp(StepRootPlanarLimitCm,0.,12.):20.,Prev+RootPlanarSpeed*Dt):0.;
    }
    if(bStepTrajectory&&bStepRootTranslationProvided)
        for(const int32 V:{0,27,28})
            Q[V]=Prior[V]=Lower[V]=Upper[V]=0.;
    for(int32 V=29;V<32;++V)
    {
        const double Prev=bHasPrevious?Previous[V]:0., Limit=FMath::DegreesToRadians(bStepTrajectory?4.:(V==31?25.:10.));
        Q[V]=Prior[V]=bRootPoseSolve?Prev:0.;
        Lower[V]=bRootPoseSolve?FMath::Max(-Limit,Prev-RootAngularSpeed*Dt):0.;
        Upper[V]=bRootPoseSolve?FMath::Min(Limit,Prev+RootAngularSpeed*Dt):0.;
    }
    const auto RootRotation=[](const double* A) {return FQuat(FVector::UpVector,A[31])*FQuat(FVector::RightVector,A[30])*FQuat(FVector::ForwardVector,A[29]);};
    const auto RootAxis=[](const double* A,int32 I) {return I==0?(FQuat(FVector::UpVector,A[31])*FQuat(FVector::RightVector,A[30])).RotateVector(FVector::ForwardVector):(I==1?FQuat(FVector::UpVector,A[31]).RotateVector(FVector::RightVector):FVector::UpVector);};
    const auto ShiftBase=[&](const FTransform& BasePose,const double* A) {
        FTransform T=BasePose; const FQuat R=RootRotation(A);
        T.SetLocation(Pivot+R.RotateVector(BasePose.GetLocation()-Pivot)+FVector(A[27],A[28],A[0]));
        T.SetRotation((R*BasePose.GetRotation()).GetNormalized());return T;
    };
    for (int32 C=0; C<4; ++C)
    {
        const FChain& Chain=Chains[C];
        if(C<2)FreeSwing[C]=bPreserveFreeSwingLegs&&!bPlantSolve&&C!=RequiredSupportFoot
            &&FMath::Abs(Offsets[C])<0.05&&MinimumOffsets[C]<RootMin-0.5;
        const int32 Parent=Ref.GetParentIndex(Chain.Joints[0].Bone);
        Base[C]=Mesh->GetSocketTransform(Mesh->GetBoneName(Parent),RTS_World);
        Targets[C]=Mesh->GetSocketTransform(Mesh->GetBoneName(Chain.Joints.Last().Bone),RTS_World);
        for (int32 I=0; I<Chain.Joints.Num(); ++I)
        {
            const auto& Joint=Chain.Joints[I]; const int32 V=Chain.Variable+I;
            Local[C][I]=Mesh->BoneSpaceTransforms[Joint.Bone];
            const FQuat Delta=(Joint.Rest.Inverse()*Local[C][I].GetRotation()).GetNormalized();
            const double Angle=FMath::UnwindRadians(2.*FMath::Atan2(
                FVector::DotProduct(FVector(Delta.X,Delta.Y,Delta.Z),Joint.Axis),Delta.W));
            Initial[V]=Q[V]=Angle; Prior[V]=(bStepTrajectory||(bPreserveFreeSwingLegs&&C<2))&&bHasPrevious ? PreviousStepAngles[V] : Angle+(bHasPrevious ? Previous[V] : 0.);
            // Departing planned support starts from the last solved joint pose,
            // then rejoins authored motion as its tracking weight fades.
            if(C<2 && bHasPrevious && ReleaseWeights && ReleaseWeights[C]>0.)
                Prior[V]=FMath::Lerp(Prior[V],PreviousStepAngles[V],ReleaseWeights[C]);
            AxisError[C]=FMath::Max(AxisError[C],BodyRotationVector(Delta*FQuat(Joint.Axis,Angle).Inverse()).Size());
            LimitError[C]=FMath::Max(LimitError[C],FMath::Max(Joint.Min-Angle,Angle-Joint.Max));
            // A small root drop can require substantial elbow flexion when an arm
            // starts straight. This is an authored-pose deviation budget, NOT
            // a physical limit: every native URDF joint bound remains hard.
            double Budget = bStepTrajectory&&C<2 ? 6.3 : C>=2 ? 1.0 : (bPlantSolve ? (I==2?1.6:.9) : .65);
            if(bPreserveFreeSwingLegs&&C<2&&bHasPrevious)
                Budget=FMath::Max(Budget,FMath::Abs(PreviousStepAngles[V]-Angle));
            Lower[V]=FMath::Max(Joint.Min,Angle-Budget); Upper[V]=FMath::Min(Joint.Max,Angle+Budget);
            if(bPreserveFreeSwingLegs&&C<2&&bHasPrevious)
            {
                // A recovering swing knee still needs a continuous branch in
                // the plant pass; releasing its target must not remove every
                // rate bound. Allow the coupled plant more motion than base IK.
                // Leave angular room for the parent's simultaneous rotation
                // and the hip's coupled axes; native per-axis motion is not
                // the final displayed bone's rotation step.
                const double Step=FMath::DegreesToRadians(bPlantSolve?300.:150.)*Dt;
                Lower[V]=FMath::Max(Lower[V],PreviousStepAngles[V]-Step);
                Upper[V]=FMath::Min(Upper[V],PreviousStepAngles[V]+Step);
                if(Lower[V]>Upper[V])
                {
                    Result->SetStringField(TEXT("error"),TEXT("Continuous leg solve exceeds authored or native joint limits"));
                    return Result;
                }
            }
            const FVector2D Range=JointRange(C,Joint);
            if(C<2&&KneeBounds[C].IsSet()&&KneeBounds[C]->Key==Joint.Bone)
            {
                // The current pose and the final contact solve share one
                // displayed-frame interval, including re-entry after a hold.
                Lower[V]=FMath::Clamp(Lower[V],Range.X,Range.Y);
                Upper[V]=FMath::Clamp(Upper[V],Range.X,Range.Y);
            }
            // Continue the same elbow/knee solution branch near a straight
            // limb. Restarting at the raw pose can pick its mirror solution.
            Q[V]=FMath::Clamp(bAuthoredArmSeed&&C>=2?Angle:Prior[V],Lower[V],Upper[V]);
            // Start the redundant elbow solution away from its nearest joint limit.
            // Subsequent frames continue the previous solution branch.
            if ((!bHasPrevious || bAuthoredArmSeed) && C>=2 && I==3) Q[V]=FMath::Clamp(Angle+(Angle>(Joint.Min+Joint.Max)*.5?-.2:.2),Lower[V],Upper[V]);
            Original[C][I]=Mesh->GetSocketTransform(Mesh->GetBoneName(Joint.Bone),RTS_World);
        }
        if ((C>=2&&bPreserveAuthoredArms) || AxisError[C]>.002 || LimitError[C]>.002)
        {
            // Retargeted HOI arms are valid authored rotations, but they are not
            // guaranteed to be expressible as one scalar rotation around each
            // native URDF axis. Do not project such arms into a different pose.
            // The foot correction can still solve root + legs; the replay actor
            // reapplies its object-contact hand IK after this solve. Custom
            // original-animation playback explicitly freezes these branches,
            // even when the joints do fit native axes: grounding cannot bend
            // the elbows just to keep the pre-grounding wrist world position.
            if(C>=2)
            {
                ActiveChain[C]=false;
                for(int32 I=0;I<Chain.Joints.Num();++I)
                {
                    const int32 V=Chain.Variable+I;
                    Q[V]=Initial[V]; Prior[V]=Initial[V];
                    Lower[V]=Upper[V]=Initial[V];
                }
                continue;
            }
            Result->SetStringField(TEXT("error"),FString::Printf(TEXT("Chain %d input is outside native axes/limits (%.6f, %.6f rad)"),C,AxisError[C],LimitError[C]));
            return Result;
        }
    }
    if (FootRotations) for (int32 I=0;I<2;++I) Targets[I].SetRotation(FootRotations[I]);
    double MinZ[2];
    for (int32 C=0; C<2; ++C) {MinZ[C]=Targets[C].GetLocation().Z+MinimumOffsets[C]; Targets[C].AddToTranslation(FVector(0,0,Offsets[C]) + (PlanarOffsets ? PlanarOffsets[C] : FVector::ZeroVector));}
    const auto Forward=[&](const double* Angles,FTransform World[4][7])
    {
        for (int32 C=0; C<4; ++C)
        {
            FTransform ShiftedBase=ShiftBase(Base[C],Angles);
            for (int32 I=0; I<Chains[C].Joints.Num(); ++I)
            {
                const auto& Joint=Chains[C].Joints[I]; FTransform Pose=Local[C][I];
                if(ActiveChain[C])
                    Pose.SetRotation((Joint.Rest*FQuat(Joint.Axis,Angles[Chains[C].Variable+I])).GetNormalized());
                World[C][I]=Pose*(I?World[C][I-1]:ShiftedBase);
            }
        }
    };
    const double TemporalScale=FMath::Sqrt((1./30.)/Dt);
    // Preserve the authored joint motion while damping changes in the IK
    // correction of a free leg. Fixed support and planned steps keep their
    // existing continuity model; never relax an anchor to smooth a swing.
    const auto TemporalWeight=[&](int32 V) {
        if(bPreserveFreeSwingLegs&&V>0&&V<13)return 20.*TemporalScale;
        const bool Swing=bPlantSolve&&!bStepTrajectory&&V>0&&V<13&&!LockedFeet[(V-1)/6];
        return (V>=29?20.:(V==0||V>=27?2.:(V<13?(bStepTrajectory?60.:(Swing?90.:10.)):8.)))*TemporalScale;
    };
    // Keep stance contacts high priority, but prefer joint articulation to
    // gratuitous root drift. These are soft pose costs, not tighter limits.
    const auto PoseWeight=[&](int32 V) {
        if(V>0&&V<13&&FreeSwing[(V-1)/6])return 20.;
        if (bStepTrajectory) return V>=29?250.:(V==0||V>=27?35.:(V<13?2.:.5));
        // Translation is measured in cm, rotation in radians. Account for the
        // torso lever arm so a large pelvis tilt is not cheaper than a small
        // translation. Apply this to yaw too, rather than trading lean for twist.
        // This preserves authored orientation softly; native joint bounds,
        // fixed contact targets and allowable root motion remain unchanged.
        constexpr double RootPositionWeight=12., RootOrientationLeverCm=37.5;
        if (V>=29) return RootPositionWeight*RootOrientationLeverCm;
        return V==0||V>=27?RootPositionWeight:(V<13?2.:.5);
    };
    // Hands are a high-priority six-dimensional target; retaining orientation
    // also retains any palm/finger contact point rigidly attached to the wrist.
    // Foot clearance is a soft goal. Preserve original hand contact ahead of it
    // to reduce residuals before the unchanged hand-contact acceptance check.
    const auto TaskWeight=[&](int32 C) {return C<2&&FreeSwing[C]?0.:C<2&&bStepTrajectory?300.*FMath::Clamp(StepFootPositionWeights[C],.01,1.):C<2?(LockedFeet&&LockedFeet[C]?300.:(bPlantSolve?FMath::Lerp(4.,300.,ReleaseWeights?FMath::Clamp(ReleaseWeights[C],0.,1.):0.):12.)):600.;};
    const auto OrientationScale=[&](int32 C) { return C<2&&bStepTrajectory?FMath::Clamp(StepFootOrientationWeights[C],0.,1.):1.; };
    const auto PositionWeight=[&](int32 C,int32 Axis) {
        // Inferred walking support owns height, not an immutable XY/roll pose.
        // Promoting all six components at a support switch abruptly ended the
        // recovering swing trajectory and fought the native joint rate bound.
        if(C<2&&bStepTrajectory&&Axis==2)return TaskWeight(C)*StepFootVerticalWeights[C];
        return C==RequiredSupportFoot&&Axis==2?300.:TaskWeight(C);
    };
    const auto PositionPoint=[&](int32 C,const FTransform& Pose) {
        return bStepTrajectory&&C==StepSupportFoot
            ? Pose.GetLocation()+Pose.GetRotation().RotateVector(StepSupportPoint)
            : Pose.GetLocation();
    };
    const auto HandReachDistance=[&](const double* Angles,int32 Side)
    {
        const auto& Band=HandReachBands[Side];
        const FVector Shoulder=ShiftBase(Original[Side+2][0],Angles).GetLocation();
        const FVector Goal=Band.GoalWorld+FVector(Angles[27],Angles[28],Angles[0])*Band.TransportAlpha;
        return FVector::Distance(Goal,Shoulder);
    };
    const auto Cost=[&](const double* Angles,const FTransform World[4][7])
    {
        double Value=0;
        for(int32 Side=0;Side<2;++Side)if(HandReachBands[Side].bEnabled)
        {
            const auto& Band=HandReachBands[Side];const double Distance=HandReachDistance(Angles,Side);
            const double Error=Distance-FMath::Clamp(Distance,Band.MinimumCm,Band.MaximumCm);
            Value+=FMath::Square(600.*Error);
        }
        for (int32 C=0; C<4; ++C)
        {
            if(!ActiveChain[C])continue;
            const FTransform& End=World[C][Chains[C].Joints.Num()-1];
            if(RequiredSupportFoot==INDEX_NONE&&!bStepTrajectory)
                Value+=FMath::Square(TaskWeight(C))*((Targets[C].GetLocation()-End.GetLocation()).SizeSquared()+
                    FMath::Square(20.*OrientationScale(C))*BodyRotationVector(Targets[C].GetRotation()*End.GetRotation().Inverse()).SizeSquared());
            else
            {
                const FVector PositionError=PositionPoint(C,Targets[C])-PositionPoint(C,End);
                for(int32 K=0;K<3;++K)Value+=FMath::Square(PositionWeight(C,K)*PositionError[K]);
                Value+=FMath::Square(TaskWeight(C))*FMath::Square(20.*OrientationScale(C))
                    *BodyRotationVector(Targets[C].GetRotation()*End.GetRotation().Inverse()).SizeSquared();
            }
            if (C<2 && SoleCorners) {
                for (const FVector& Corner:SoleCorners[C]) {
                    const FVector SolePoint=End.GetLocation()+End.GetRotation().RotateVector(Corner);
                    Value+=10000.*FMath::Square(FMath::Max(0.,.1-FVector::DotProduct(SolePoint-Floors[C],Normals[C])));
                }
            } else if (C<2) Value+=10000.*FMath::Square(FMath::Max(0.,MinZ[C]-End.GetLocation().Z));
        }
        // Avoid the ill-conditioned straight-knee branch while a foot is
        // constrained. A small soft reserve is cheaper than a knee snap; it
        // never exceeds the authored knee flexion and is not a hard limit.
        if (bPlantSolve) for (int32 C=0;C<2;++C) if (LockedFeet[C])
        {
            const int32 V=Chains[C].Variable+3;
            const double Reserve=FMath::Clamp(Initial[V],0.,FMath::DegreesToRadians(18.));
            Value+=FMath::Square(100.*FMath::Max(0.,Reserve-Angles[V]));
        }
        for (int32 V=0; V<BodyVariables; ++V) Value+=FMath::Square(TemporalWeight(V)*(Angles[V]-Prior[V]))+
            FMath::Square(PoseWeight(V)*(Angles[V]-Initial[V]));
        return Value;
    };
    int32 Iterations=0;
    // Avoid accepting a partially converged contact compromise solely because
    // the old iteration cap was reached. All contact checks remain unchanged.
    for (; Iterations<(bPlantSolve&&!bStepTrajectory?256:96); ++Iterations)
    {
        FTransform World[4][7]; Forward(Q,World); const double CurrentCost=Cost(Q,World);
        double A[BodyVariables][BodyVariables]={}, B[BodyVariables]={}, Step[BodyVariables]={};
        const auto AddRow=[&](const double* Row,double Error,double Weight)
        {
            const double W=Weight*Weight;
            for (int32 R=0; R<BodyVariables; ++R)
            {
                B[R]+=W*Row[R]*Error;
                for (int32 C=0; C<BodyVariables; ++C) A[R][C]+=W*Row[R]*Row[C];
            }
        };
        for(int32 Side=0;Side<2;++Side)if(HandReachBands[Side].bEnabled)
        {
            const auto& Band=HandReachBands[Side];const double Distance=HandReachDistance(Q,Side);
            const double Error=FMath::Clamp(Distance,Band.MinimumCm,Band.MaximumCm)-Distance;
            if(FMath::Abs(Error)<1.e-6)continue;
            double Row[BodyVariables]={};
            for(int32 V:{0,27,28,29,30,31})
            {
                double Trial[BodyVariables];for(int32 K=0;K<BodyVariables;++K)Trial[K]=Q[K];
                const double Epsilon=V>=29?1.e-5:1.e-4;Trial[V]+=Epsilon;
                Row[V]=(HandReachDistance(Trial,Side)-Distance)/Epsilon;
            }
            AddRow(Row,Error,600.);
        }
        for (int32 C=0; C<4; ++C)
        {
            if(!ActiveChain[C])continue;
            const FChain& Chain=Chains[C]; const FTransform& End=World[C][Chain.Joints.Num()-1];
            const FVector Point=PositionPoint(C,End);
            const FVector P=PositionPoint(C,Targets[C])-Point;
            const FVector R=BodyRotationVector(Targets[C].GetRotation()*End.GetRotation().Inverse())*20.;
            double J[6][BodyVariables]={}; J[2][0]=1.; J[0][27]=1.; J[1][28]=1.;
            for(int32 I=0;I<3;++I)
            {
                const FVector Axis=RootAxis(Q,I), Linear=FVector::CrossProduct(Axis,Point-Pivot-FVector(Q[27],Q[28],Q[0]));
                for(int32 K=0;K<3;++K){J[K][29+I]=Linear[K];J[K+3][29+I]=20.*Axis[K];}
            }
            for (int32 I=0; I<Chain.Joints.Num(); ++I)
            {
                const FVector Axis=World[C][I].GetRotation().RotateVector(Chain.Joints[I].Axis);
                const FVector Linear=FVector::CrossProduct(Axis,Point-World[C][I].GetLocation());
                for (int32 K=0; K<3; ++K) {J[K][Chain.Variable+I]=Linear[K]; J[K+3][Chain.Variable+I]=20.*Axis[K];}
            }
            for (int32 K=0; K<3; ++K) {AddRow(J[K],P[K],PositionWeight(C,K)); AddRow(J[K+3],R[K],TaskWeight(C)*OrientationScale(C));}
            if (C<2 && SoleCorners) {
                for (const FVector& Corner:SoleCorners[C]) {
                    const FVector SolePoint=End.GetLocation()+End.GetRotation().RotateVector(Corner);
                    const double Penetration=.1-FVector::DotProduct(SolePoint-Floors[C],Normals[C]);
                    if(Penetration<=0.) continue;
                    double Row[BodyVariables]={}; Row[0]=Normals[C].Z; Row[27]=Normals[C].X; Row[28]=Normals[C].Y;
                    for(int32 I=0;I<3;++I) Row[29+I]=FVector::DotProduct(FVector::CrossProduct(RootAxis(Q,I),SolePoint-Pivot-FVector(Q[27],Q[28],Q[0])),Normals[C]);
                    for(int32 I=0;I<Chain.Joints.Num();++I) {
                        const FVector Axis=World[C][I].GetRotation().RotateVector(Chain.Joints[I].Axis);
                        Row[Chain.Variable+I]=FVector::DotProduct(FVector::CrossProduct(Axis,SolePoint-World[C][I].GetLocation()),Normals[C]);
                    }
                    AddRow(Row,Penetration,100.);
                }
            } else if(C<2 && End.GetLocation().Z<MinZ[C]) AddRow(J[2],MinZ[C]-End.GetLocation().Z,100.);
        }
        if (bPlantSolve) for (int32 C=0;C<2;++C) if (LockedFeet[C])
        {
            const int32 V=Chains[C].Variable+3;
            const double Reserve=FMath::Clamp(Initial[V],0.,FMath::DegreesToRadians(18.));
            if (Q[V]<Reserve)
            {
                double Row[BodyVariables]={};Row[V]=1.;AddRow(Row,Reserve-Q[V],100.);
            }
        }
        for (int32 V=0; V<BodyVariables; ++V)
        {
            const double T=FMath::Square(TemporalWeight(V)), P=FMath::Square(PoseWeight(V));
            A[V][V]+=.04+T+P; B[V]+=T*(Prior[V]-Q[V])+P*(Initial[V]-Q[V]);
        }
        // Resolve the normal equations again with outward-moving bound
        // variables fixed. Merely clipping an unconstrained step can stall
        // all other joints at a root-speed or joint-correction boundary.
        bool Fixed[BodyVariables]={}, Solved=false;
        for (int32 Pass=0; Pass<=BodyVariables; ++Pass)
        {
            double ConstrainedA[BodyVariables][BodyVariables], ConstrainedB[BodyVariables];
            for (int32 R=0; R<BodyVariables; ++R)
            {
                ConstrainedB[R]=Fixed[R]?0.:B[R];
                for (int32 C=0; C<BodyVariables; ++C)
                    ConstrainedA[R][C]=(Fixed[R]||Fixed[C])?(R==C?1.:0.):A[R][C];
            }
            if (!BodyLinearSolve(ConstrainedA,ConstrainedB,Step)) break;
            bool Added=false;
            for (int32 V=0; V<BodyVariables; ++V)
                if (!Fixed[V] && ((Q[V]<=Lower[V]+1e-7 && Step[V]<0.) || (Q[V]>=Upper[V]-1e-7 && Step[V]>0.)))
                {Fixed[V]=true; Added=true;}
            if (!Added) {Solved=true; break;}
        }
        if (!Solved) break;
        double Scale=1.;
        for (int32 V=0; V<BodyVariables; ++V) Scale=FMath::Min(Scale,(V==0||V==27||V==28?.25:.06)/FMath::Max(FMath::Abs(Step[V]),1e-9));
        bool Accepted=false;
        for (double Rate=Scale; Rate>=Scale/64.; Rate*=.5)
        {
            double Trial[BodyVariables];
            for (int32 V=0; V<BodyVariables; ++V) Trial[V]=FMath::Clamp(Q[V]+Rate*Step[V],Lower[V],Upper[V]);
            FTransform TrialWorld[4][7]; Forward(Trial,TrialWorld);
            if (Cost(Trial,TrialWorld)<CurrentCost-1e-10)
            {for (int32 V=0; V<BodyVariables; ++V) Q[V]=Trial[V]; Accepted=true; break;}
        }
        if (!Accepted)
        {
            // Clipping a coupled Newton step at several bounds need not leave a
            // descent direction. Continue with a diagonally scaled projected
            // gradient instead of accepting that partially solved pose.
            double GradientScale=1.;
            for(int32 V=0;V<BodyVariables;++V)
            {
                Step[V]=B[V]/FMath::Max(A[V][V],1e-9);
                GradientScale=FMath::Min(GradientScale,(V==0||V==27||V==28?.1:.025)/FMath::Max(FMath::Abs(Step[V]),1e-9));
            }
            for(double Rate=GradientScale;Rate>=GradientScale/1024.;Rate*=.5)
            {
                double Trial[BodyVariables];
                for(int32 V=0;V<BodyVariables;++V) Trial[V]=FMath::Clamp(Q[V]+Rate*Step[V],Lower[V],Upper[V]);
                FTransform TrialWorld[4][7];Forward(Trial,TrialWorld);
                if(Cost(Trial,TrialWorld)<CurrentCost-1e-10)
                {for(int32 V=0;V<BodyVariables;++V)Q[V]=Trial[V];Accepted=true;break;}
            }
        }
        if (!Accepted) break;
    }
    FTransform Final[4][7]; Forward(Q,Final);
    TArray<TSharedPtr<FJsonValue>> FootReports,HandReports;
    double MaxHandPosition=0,MaxHandRotation=0;
    for (int32 C=0; C<4; ++C)
    {
        const FChain& Chain=Chains[C]; const int32 Last=Chain.Joints.Num()-1;
        const double P=FVector::Distance(Final[C][Last].GetLocation(),Targets[C].GetLocation());
        const double R=FMath::RadiansToDegrees(BodyRotationVector(Targets[C].GetRotation()*Final[C][Last].GetRotation().Inverse()).Size());
        if (C>=2 && ActiveChain[C]) {MaxHandPosition=FMath::Max(MaxHandPosition,P); MaxHandRotation=FMath::Max(MaxHandRotation,R);}
        TSharedRef<FJsonObject> Report=MakeShared<FJsonObject>();
        Report->SetStringField(TEXT("solver"),TEXT("G1_coupled_native_joint_DLS"));
        Report->SetNumberField(TEXT("target_residual_cm"),P); Report->SetNumberField(TEXT("orientation_error_degrees"),R);
        if (bStepTrajectory&&C==StepSupportFoot)
            Report->SetNumberField(TEXT("material_target_residual_cm"),
                FVector::Distance(PositionPoint(C,Final[C][Last]),PositionPoint(C,Targets[C])));
        Report->SetNumberField(TEXT("input_axis_residual_degrees"),FMath::RadiansToDegrees(AxisError[C]));
        Report->SetNumberField(TEXT("input_limit_excess_degrees"),FMath::RadiansToDegrees(FMath::Max(0.,LimitError[C])));
        Report->SetBoolField(TEXT("active_in_body_solver"),ActiveChain[C]);
        Report->SetBoolField(TEXT("preserved_from_retargeted_pose"),C>=2&&!ActiveChain[C]);
        Report->SetBoolField(TEXT("free_swing_follows_authored_pose"),C<2&&FreeSwing[C]);
        Report->SetNumberField(TEXT("iterations"),Iterations); Report->SetBoolField(TEXT("converged"),P<.1&&R<.2);
        TArray<TSharedPtr<FJsonValue>> JointReports; double LengthError=0;
        for (int32 I=0; I<=Last; ++I)
        {
            const auto& Joint=Chain.Joints[I]; const int32 V=Chain.Variable+I;
            TSharedRef<FJsonObject> J=MakeShared<FJsonObject>();
            J->SetStringField(TEXT("bone"),Mesh->GetBoneName(Joint.Bone).ToString());
            J->SetNumberField(TEXT("before_rad"),Initial[V]); J->SetNumberField(TEXT("after_rad"),Q[V]);
            J->SetNumberField(TEXT("min_rad"),Joint.Min); J->SetNumberField(TEXT("max_rad"),Joint.Max);
            JointReports.Add(MakeShared<FJsonValueObject>(J));
            const FVector P0=I?Original[C][I-1].GetLocation():Base[C].GetLocation();
            const FVector P1=I?Final[C][I-1].GetLocation():ShiftBase(Base[C],Q).GetLocation();
            LengthError=FMath::Max(LengthError,FMath::Abs(FVector::Distance(Original[C][I].GetLocation(),P0)-FVector::Distance(Final[C][I].GetLocation(),P1)));
        }
        Report->SetArrayField(TEXT("joints"),JointReports);
        Report->SetNumberField(TEXT("max_segment_length_change_cm"),LengthError);
        Report->SetNumberField(TEXT("actual_ankle_z_change_cm"),Final[C][Last].GetLocation().Z-Original[C][Last].GetLocation().Z);
        if(C<2 && SoleCorners)
        {
            double SupportGap=TNumericLimits<double>::Max();
            for(const FVector& Corner:SoleCorners[C])
                SupportGap=FMath::Min(SupportGap,FVector::DotProduct(Final[C][Last].GetLocation()+Final[C][Last].GetRotation().RotateVector(Corner)-Floors[C],Normals[C]));
            Report->SetNumberField(TEXT("minimum_support_vertex_gap_cm"),SupportGap);
        }
        (C<2?FootReports:HandReports).Add(MakeShared<FJsonValueObject>(Report));
    }
    Result->SetArrayField(TEXT("feet"),FootReports); Result->SetArrayField(TEXT("hands"),HandReports);
    Result->SetNumberField(TEXT("root_roll_degrees"),FMath::RadiansToDegrees(Q[29])); Result->SetNumberField(TEXT("root_pitch_degrees"),FMath::RadiansToDegrees(Q[30])); Result->SetNumberField(TEXT("root_yaw_degrees"),FMath::RadiansToDegrees(Q[31]));
    Result->SetNumberField(TEXT("root_x_cm"),Q[27]); Result->SetNumberField(TEXT("root_y_cm"),Q[28]);
    Result->SetNumberField(TEXT("root_z_cm"),Q[0]); Result->SetNumberField(TEXT("root_step_cm"),Q[0]-PrevRoot);
    Result->SetNumberField(TEXT("max_hand_position_error_cm"),MaxHandPosition);
    Result->SetNumberField(TEXT("max_hand_orientation_error_degrees"),MaxHandRotation);
    // Atomic acceptance: never detach a hand to hide a foot reach failure.
    if (MaxHandPosition>.05 || MaxHandRotation>.15)
    {Result->SetStringField(TEXT("error"),TEXT("Body correction rejected: original hand contacts not preserved")); bHasPrevious=false; return Result;}
    const int32 Pelvis=Mesh->GetBoneIndex(TEXT("pelvis")), Parent=Ref.GetParentIndex(Pelvis);
    const FTransform ParentWorld=Parent==INDEX_NONE?Mesh->GetComponentTransform():Mesh->GetSocketTransform(Mesh->GetBoneName(Parent),RTS_World);
    Mesh->BoneSpaceTransforms[Pelvis]=ShiftBase(RawPelvis,Q).GetRelativeTransform(ParentWorld);
    double TranslationError=0,ScaleError=0;
    for (int32 C=0; C<4; ++C) if(ActiveChain[C]) for (int32 I=0; I<Chains[C].Joints.Num(); ++I)
    {
        const auto& Joint=Chains[C].Joints[I]; const int32 V=Chains[C].Variable+I;
        FTransform& Pose=Mesh->BoneSpaceTransforms[Joint.Bone];
        Pose.SetRotation((Joint.Rest*FQuat(Joint.Axis,Q[V])).GetNormalized());
        TranslationError=FMath::Max(TranslationError,FVector::Distance(Pose.GetLocation(),Local[C][I].GetLocation()));
        ScaleError=FMath::Max(ScaleError,FVector::Distance(Pose.GetScale3D(),Local[C][I].GetScale3D()));
    }
    Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
    for (int32 V=0; V<BodyVariables; ++V) {Previous[V]=Q[V]-Initial[V];PreviousStepAngles[V]=Q[V];} bHasPrevious=true;
    for (auto& Reports:{&FootReports,&HandReports}) for (const auto& Value:*Reports)
    {
        const auto Report=Value->AsObject(); Report->SetBoolField(TEXT("applied"),true);
        Report->SetNumberField(TEXT("max_local_translation_change"),TranslationError);
        Report->SetNumberField(TEXT("max_local_scale_change"),ScaleError);
    }
    Result->SetBoolField(TEXT("applied"),true);
    Result->SetBoolField(TEXT("leg_only_fallback"),!ActiveChain[2]||!ActiveChain[3]);
    return Result;
}
