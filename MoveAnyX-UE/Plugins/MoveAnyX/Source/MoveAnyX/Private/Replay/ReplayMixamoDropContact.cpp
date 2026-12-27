#include "ReplayMixamoDropContact.h"
#include "EgoDropTypes.h"
#include "Components/PoseableMeshComponent.h"
#include "Components/PrimitiveComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "Dom/JsonObject.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"

namespace MixamoDropContact
{
float Ease(float X){X=FMath::Clamp(X,0.f,1.f);return X*X*(3-2*X);}
void Vec(TSharedRef<FJsonObject> J,const TCHAR* Name,const FVector& P)
{TArray<TSharedPtr<FJsonValue>> A;for(double V:{P.X,P.Y,P.Z})A.Add(MakeShared<FJsonValueNumber>(V));J->SetArrayField(Name,A);}
FVector RotVector(FQuat Q)
{Q.Normalize();if(Q.W<0)Q=Q*-1.;FVector V(Q.X,Q.Y,Q.Z);const double L=V.Size();return L<1e-9?V*2:V*(2*FMath::Atan2(L,Q.W)/L);}
TArray<FVector> Extremes(const TArray<FVector>& Surface,FVector Finger,FVector Across,FVector Palm)
{
    TArray<FVector> Directions,Result;TSet<int32> Added;
    for(double X:{-1.,0.,1.})for(double Y:{-1.,0.,1.})for(double Z:{-1.,0.,1.})
        if(X||Y||Z)Directions.Add(Finger*X+Across*Y+Palm*Z);
    // Include the directions searched by palm tilt, not just an AABB.
    for(int D=-40;D<=40;D+=5){const double A=FMath::DegreesToRadians(double(D));Directions.Add(Palm*FMath::Cos(A)+Finger*FMath::Sin(A));}
    for(const auto& D:Directions)
    {
        double Best=-1e20;int32 Index=INDEX_NONE;
        for(int I=0;I<Surface.Num();++I){const double V=FVector::DotProduct(Surface[I],D);if(V>Best){Best=V;Index=I;}}
        if(Index!=INDEX_NONE&&!Added.Contains(Index)){Added.Add(Index);Result.Add(Surface[Index]);}
    }
    return Result;
}
bool Linear(double A[7][7],double B[7],double X[7])
{
    for(int C=0;C<7;++C)
    {
        int P=C;for(int R=C+1;R<7;++R)if(FMath::Abs(A[R][C])>FMath::Abs(A[P][C]))P=R;
        if(FMath::Abs(A[P][C])<1e-12)return false;
        for(int K=C;K<7;++K)Swap(A[C][K],A[P][K]);Swap(B[C],B[P]);
        const double D=A[C][C];for(int K=C;K<7;++K)A[C][K]/=D;B[C]/=D;
        for(int R=0;R<7;++R)if(R!=C){const double F=A[R][C];for(int K=C;K<7;++K)A[R][K]-=F*A[C][K];B[R]-=F*B[C];}
    }
    for(int I=0;I<7;++I)X[I]=B[I];return true;
}
struct FArm
{
    const FReplayRobotBodyIK::FChain* Chain=nullptr;
    FTransform Base,Local[7];double Raw[7]={},Q[7]={},Low[7]={},High[7]={};
    FVector ContactOffset=FVector::ZeroVector;
    double OrientationWeightCm=10.;
    TFunction<double(const FTransform&)> Penetration;
    FVector Point(const FTransform& T) const {return T.GetLocation()+T.GetRotation().RotateVector(ContactOffset);}
    FTransform FK(const double* Angles) const
    {
        FTransform T=Base;
        for(int I=0;I<7;++I){FTransform L=Local[I];const auto& J=Chain->Joints[I];L.SetRotation((J.Rest*FQuat(J.Axis,Angles[I])).GetNormalized());T=L*T;}
        return T;
    }
    double Cost(const double* V,const FTransform& Goal) const
    {const FTransform T=FK(V);return FVector::DistSquared(Point(T),Point(Goal))+FMath::Square(OrientationWeightCm*T.GetRotation().AngularDistance(Goal.GetRotation()))+(Penetration?400*FMath::Square(Penetration(T)):0.);}
    void Solve(const FTransform& Goal,const double* Prior)
    {
        for(int Iter=0;Iter<70;++Iter)
        {
            const auto T=FK(Q);const FVector P=Point(Goal)-Point(T);
            const FVector O=RotVector(Goal.GetRotation()*T.GetRotation().Inverse())*OrientationWeightCm;
            const double Pen=Penetration?Penetration(T):0.;
            double E[7]={P.X,P.Y,P.Z,O.X,O.Y,O.Z,-20*Pen};double J[7][7]={};
            for(int C=0;C<7;++C)
            {
                double Trial[7];for(int I=0;I<7;++I)Trial[I]=Q[I];Trial[C]+=.0001;
                const auto B=FK(Trial);const FVector DP=(Point(B)-Point(T))/.0001;
                const FVector DO=RotVector(B.GetRotation()*T.GetRotation().Inverse())*(OrientationWeightCm/.0001);
                J[0][C]=DP.X;J[1][C]=DP.Y;J[2][C]=DP.Z;J[3][C]=DO.X;J[4][C]=DO.Y;J[5][C]=DO.Z;J[6][C]=Penetration?20*(Penetration(B)-Pen)/.0001:0.;
            }
            double A[7][7]={},B[7]={},D[7]={};
            for(int I=0;I<7;++I)
            {
                for(int K=0;K<7;++K)for(int R=0;R<7;++R)A[I][K]+=J[R][I]*J[R][K];
                for(int R=0;R<7;++R)B[I]+=J[R][I]*E[R];
                A[I][I]+=.08;B[I]+=.005*(Raw[I]-Q[I])+.025*(Prior[I]-Q[I]);
            }
            // Active native limits must be part of the linear solve. Clipping an
            // unconstrained wrist step afterwards can stall the whole arm.
            double FullA[7][7],FullB[7];for(int I=0;I<7;++I){FullB[I]=B[I];for(int K=0;K<7;++K)FullA[I][K]=A[I][K];}
            bool Fixed[7]={};double Bound[7]={};bool Solved=false;
            for(int Active=0;Active<8;++Active)
            {
                for(int I=0;I<7;++I){B[I]=FullB[I];for(int K=0;K<7;++K){A[I][K]=FullA[I][K];if(Fixed[K])B[I]-=FullA[I][K]*Bound[K];}}
                for(int I=0;I<7;++I)if(Fixed[I]){for(int K=0;K<7;++K){A[I][K]=0;A[K][I]=0;}A[I][I]=1;B[I]=Bound[I];}
                if(!Linear(A,B,D))break;Solved=true;bool Added=false;
                for(int I=0;I<7;++I)if(!Fixed[I]&&((Q[I]<=Low[I]+1e-5&&D[I]<0)||(Q[I]>=High[I]-1e-5&&D[I]>0)))
                {Fixed[I]=true;Bound[I]=0.;Added=true;}
                if(!Added)break;
            }
            if(!Solved)break;
            double Length=0;for(double X:D)Length+=X*X;const double Scale=FMath::Min(1.,.3/FMath::Sqrt(FMath::Max(Length,1e-12)));
            bool Changed=false;double Before=Cost(Q,Goal);
            for(double Step:{1.,.5,.2,.05})
            {
                double Trial[7];for(int I=0;I<7;++I)Trial[I]=FMath::Clamp(Q[I]+D[I]*Scale*Step,Low[I],High[I]);
                if(Cost(Trial,Goal)<=Before+1e-8){for(int I=0;I<7;++I)Q[I]=Trial[I];Changed=true;break;}
            }
            if(!Changed||Cost(Q,Goal)<1e-5)break;
        }
    }
};
}

void FReplayMixamoDropContact::ResetContact()
{bActive=false;bHasPrevious=false;LastTime=-1;Support.Reset();ContactHandPose=0;ContactTiltDegrees=0.;ContactPalmOffset=PalmOffset;ReachBody=FReplayRobotBodyIK();}

bool FReplayMixamoDropContact::Initialize(UPoseableMeshComponent* Mesh,FString& Error)
{
    using namespace MixamoDropContact;
    if(!Profile.Initialize(Mesh)){Error=Profile.ProfileError;return false;}
    auto* Asset=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    if(GeometryMesh.Get()==Asset&&!HandSurface.IsEmpty())return true;
    const int32 Wrist=Mesh->GetBoneIndex(TEXT("left_wrist_yaw_link"));
    for(FName N:{FName(TEXT("left_hand_index_0_link")),FName(TEXT("left_hand_middle_0_link"))})
        if(Mesh->GetBoneIndex(N)==INDEX_NONE){Error=TEXT("G1 palm reference bones missing");return false;}
    const FTransform W=Mesh->GetSocketTransform(TEXT("left_wrist_yaw_link"),RTS_World);
    const FVector I=W.GetRotation().UnrotateVector(Mesh->GetSocketLocation(TEXT("left_hand_index_0_link"))-W.GetLocation());
    const FVector M=W.GetRotation().UnrotateVector(Mesh->GetSocketLocation(TEXT("left_hand_middle_0_link"))-W.GetLocation());
    const FVector Center=(I+M)*.5;FingerAxis=Center.GetSafeNormal();
    AcrossAxis=FVector::VectorPlaneProject(I-M,FingerAxis).GetSafeNormal();
    PalmNormal=-FVector::CrossProduct(FingerAxis,AcrossAxis).GetSafeNormal();
    auto* Render=Asset->GetResourceForRendering();
    if(!Render||Render->LODRenderData.IsEmpty()){Error=TEXT("G1 hand render geometry unavailable");return false;}
    auto& LOD=Render->LODRenderData[0];
    if(!LOD.SkinWeightVertexBuffer.GetNeedsCPUAccess()||!LOD.StaticVertexBuffers.PositionVertexBuffer.GetAllowCPUAccess())
    {Error=TEXT("G1 hand geometry requires CPU access");return false;}
    const auto& Ref=Asset->GetRefSkeleton();TArray<FMatrix44f> Matrices;Mesh->CacheRefToLocalMatrices(Matrices);
    HandVertices.Empty();PalmSurface.Empty();TArray<FVector> Surface;double PalmDepth=-1.e8;const double Along=Center.Size()*.8;
    for(const auto& Section:LOD.RenderSections)for(uint32 V=Section.BaseVertexIndex;V<Section.BaseVertexIndex+Section.NumVertices;++V)
    {
        uint32 Total=0,Hand=0,Palm=0;
        for(uint32 K=0;K<LOD.SkinWeightVertexBuffer.GetMaxBoneInfluences();++K)
        {
            const uint32 Weight=LOD.SkinWeightVertexBuffer.GetBoneWeight(V,K);Total+=Weight;if(!Weight)continue;
            const int32 B=Section.BoneMap[LOD.SkinWeightVertexBuffer.GetBoneIndex(V,K)];
            int32 Parent=B;while(Parent!=INDEX_NONE&&Parent!=Wrist)Parent=Ref.GetParentIndex(Parent);
            if(Parent==Wrist)Hand+=Weight;
            if(Ref.GetBoneName(B)==TEXT("left_hand_palm_link"))Palm+=Weight;
        }
        if(!Total||Hand*2<Total)continue;HandVertices.Add(V);
        const FVector P=Mesh->GetComponentTransform().TransformPosition(FVector(USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,V,LOD,LOD.SkinWeightVertexBuffer,Matrices)));
        const FVector L=W.GetRotation().UnrotateVector(P-W.GetLocation());Surface.Add(L);if(Palm*2>=Total)PalmSurface.Add(L);
        if(Palm*2>=Total&&FMath::Abs(FVector::DotProduct(L,FingerAxis)-Along)<2.&&FMath::Abs(FVector::DotProduct(L,AcrossAxis))<2.5)
            PalmDepth=FMath::Max(PalmDepth,FVector::DotProduct(L,PalmNormal));
    }
    if(Surface.IsEmpty()||PalmDepth< -100){Error=TEXT("Cannot measure G1 palm patch");return false;}
    PalmOffset=FingerAxis*Along+PalmNormal*PalmDepth;
    HandSurface=Extremes(Surface,FingerAxis,AcrossAxis,PalmNormal);HandSurface.Add(PalmOffset);
    ContactPalmOffset=PalmOffset;
    // The official Dex3 thumb flexion joint has URDF Z axis and [-35,60] deg
    // limits. Reuse the wrist's native Z direction through the reference frames.
    ThumbBone=Mesh->GetBoneIndex(TEXT("left_hand_thumb_1_link"));
    if(ThumbBone==INDEX_NONE){Error=TEXT("G1 native thumb joint missing");return false;}
    const auto& Rest=Ref.GetRefBonePose();
    auto Reference=[&](int B){FQuat Q=Rest[B].GetRotation();while((B=Ref.GetParentIndex(B))!=INDEX_NONE)Q=Rest[B].GetRotation()*Q;return Q.GetNormalized();};
    ThumbRest=Rest[ThumbBone].GetRotation();
    ThumbAxis=Reference(ThumbBone).UnrotateVector(Reference(Wrist).RotateVector(Profile.Chains[2].Joints.Last().Axis)).GetSafeNormal();
    ThumbSpreadBone=Mesh->GetBoneIndex(TEXT("left_hand_thumb_0_link"));
    if(ThumbSpreadBone==INDEX_NONE){Error=TEXT("G1 native thumb spread joint missing");return false;}
    ThumbSpreadRest=Rest[ThumbSpreadBone].GetRotation();
    const auto& PitchJoint=Profile.Chains[2].Joints[5];
    ThumbSpreadAxis=Reference(ThumbSpreadBone).UnrotateVector(Reference(PitchJoint.Bone).RotateVector(PitchJoint.Axis)).GetSafeNormal();
    const FTransform OriginalSpread=Mesh->BoneSpaceTransforms[ThumbSpreadBone];
    const FTransform OriginalThumb=Mesh->BoneSpaceTransforms[ThumbBone];
    const FQuat RawDelta=(ThumbRest.Inverse()*OriginalThumb.GetRotation()).GetNormalized();
    const double RawAngle=FMath::UnwindRadians(2*FMath::Atan2(FVector::DotProduct(FVector(RawDelta.X,RawDelta.Y,RawDelta.Z),ThumbAxis),RawDelta.W));
    HandPoses.Empty();FHandPose RawPose;RawPose.ThumbAngle=RawAngle;RawPose.Surface=HandSurface;HandPoses.Add(MoveTemp(RawPose));
    for(double Spread:{-60.,0.,60.})for(double Degrees:{40.,60.})
    {
        FHandPose Pose;Pose.ThumbAngle=FMath::DegreesToRadians(Degrees);Pose.ThumbSpread=FMath::DegreesToRadians(Spread);
        Mesh->BoneSpaceTransforms[ThumbSpreadBone].SetRotation((ThumbSpreadRest*FQuat(ThumbSpreadAxis,Pose.ThumbSpread)).GetNormalized());
        Mesh->BoneSpaceTransforms[ThumbBone].SetRotation((ThumbRest*FQuat(ThumbAxis,Pose.ThumbAngle)).GetNormalized());
        Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
        Pose.Surface=Extremes(MeasureHand(Mesh),FingerAxis,AcrossAxis,PalmNormal);HandPoses.Add(MoveTemp(Pose));
    }
    Mesh->BoneSpaceTransforms[ThumbSpreadBone]=OriginalSpread;Mesh->BoneSpaceTransforms[ThumbBone]=OriginalThumb;Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
    GeometryMesh=Asset;return true;
}

TArray<FVector> FReplayMixamoDropContact::MeasureHand(UPoseableMeshComponent* Mesh) const
{
    auto& LOD=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetResourceForRendering()->LODRenderData[0];
    TArray<FMatrix44f> Matrices;Mesh->CacheRefToLocalMatrices(Matrices);
    const FTransform W=Mesh->GetSocketTransform(TEXT("left_wrist_yaw_link"),RTS_World);
    TArray<FVector> Points;Points.Reserve(HandVertices.Num());
    for(uint32 V:HandVertices)
    {
        const FVector P=Mesh->GetComponentTransform().TransformPosition(FVector(USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,V,LOD,LOD.SkinWeightVertexBuffer,Matrices)));
        Points.Add(W.GetRotation().UnrotateVector(P-W.GetLocation()));
    }
    return Points;
}

TSharedRef<FJsonObject> FReplayMixamoDropContact::Evaluate(UPoseableMeshComponent* Mesh,UEgoDropProfile* Source,
    bool bDropActive,float T,FVector Hint,FVector Direction,bool bApply,float Dt)
{
    using namespace MixamoDropContact;
    auto Out=MakeShared<FJsonObject>();Out->SetBoolField(TEXT("applied"),false);
    Out->SetStringField(TEXT("policy"),TEXT("Mixamo_jump_down_rail_G1_palm_only_v1"));
    if(!Mesh||!Source){Out->SetStringField(TEXT("error"),TEXT("Explicit drop profile is required"));return Out;}
    if(!bApply){auto Copy=*this;const auto Pose=Mesh->BoneSpaceTransforms;auto R=Copy.Evaluate(Mesh,Source,bDropActive,T,Hint,Direction,true,Dt);
        Mesh->BoneSpaceTransforms=Pose;Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();R->SetBoolField(TEXT("preview"),true);return R;}
    if(!bDropActive){ResetContact();return Out;}
    const auto& H=Source->Action.SupportHand;constexpr float Begin=.06f;const float End=H.Exit+.24f;
    if(T<Begin||T>=End){ResetContact();return Out;}
    FString Error;if(!Initialize(Mesh,Error)){Out->SetStringField(TEXT("error"),Error);return Out;}
    if(bActive&&T<LastTime-.001f)ResetContact();
    Dt=FMath::Clamp(Dt,.001f,.1f);
    const auto& Chain=Profile.Chains[2];const auto& Ref=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton();
    FArm Arm;Arm.Chain=&Chain;Arm.Base=Mesh->GetSocketTransform(Mesh->GetBoneName(Ref.GetParentIndex(Chain.Joints[0].Bone)),RTS_World);
    double AxisError=0;
    for(int I=0;I<7;++I)
    {
        const auto& J=Chain.Joints[I];Arm.Local[I]=Mesh->BoneSpaceTransforms[J.Bone];
        const FQuat D=(J.Rest.Inverse()*Arm.Local[I].GetRotation()).GetNormalized();
        Arm.Raw[I]=FMath::UnwindRadians(2*FMath::Atan2(FVector::DotProduct(FVector(D.X,D.Y,D.Z),J.Axis),D.W));
        AxisError=FMath::Max(AxisError,RotVector(D*FQuat(J.Axis,Arm.Raw[I]).Inverse()).Size());
        Arm.Q[I]=bHasPrevious?Previous[I]:Arm.Raw[I];
        Arm.Low[I]=J.Min;Arm.High[I]=J.Max;
        if(bHasPrevious){Arm.Low[I]=FMath::Max(J.Min,Previous[I]-12.*Dt);Arm.High[I]=FMath::Min(J.Max,Previous[I]+12.*Dt);}
        Arm.Q[I]=FMath::Clamp(Arm.Q[I],Arm.Low[I],Arm.High[I]);
    }
    const FTransform Raw=Mesh->GetSocketTransform(TEXT("left_wrist_yaw_link"),RTS_World);

    FCollisionQueryParams Query(SCENE_QUERY_STAT(MixamoDropPalm),true,Mesh->GetOwner());
    auto SurfaceGap=[&](const FTransform& W,UPrimitiveComponent* Component,const TArray<FVector>& Points)
    {
        double Gap=1e8;
        for(const FVector& L:Points)
        {
            const FVector P=W.GetLocation()+W.GetRotation().RotateVector(L);FHitResult Hit;
            if(Mesh->GetWorld()->LineTraceSingleByChannel(Hit,P+FVector(0,0,30),P-FVector(0,0,30),ECC_Visibility,Query)&&Hit.GetComponent()==Component)
                Gap=FMath::Min(Gap,FVector::DotProduct(P-Hit.ImpactPoint,Hit.ImpactNormal));
        }
        return Gap;
    };
    if(!bActive)
    {
        Forward=Direction.GetSafeNormal2D();if(Forward.IsNearlyZero()){Out->SetStringField(TEXT("error"),TEXT("Drop approach direction is required"));return Out;}
        const FVector Side=FVector::CrossProduct(FVector::UpVector,Forward);double Best=1e20;FTransform BestW;FHitResult BestHit;
        int BestPose=0;double BestTilt=0.;FVector BestPalm=PalmOffset;
        int SurfaceHits=0,RejectedGeometry=0;
        // Same geometry policy for rail and platform. Preserve the existing
        // authored hand whenever it fits; adapt only when geometry requires it.
        for(int Pass=0;Pass<2&&Best>=1e19;++Pass)
        for(int PoseIndex=Pass?1:0;PoseIndex<(Pass?HandPoses.Num():1);++PoseIndex)
        for(double Tilt:{0.,-20.,-30.,-35.})for(double Roll:{0.,-30.,30.,-40.,40.})
        {
            if(!Pass&&(Tilt!=0.||Roll!=0.))continue;
            for(double Along:{-4.,0.,4.,-2.,2.})for(double Across:{0.,-3.,3.,-6.})
            {
                if(!Pass&&(Along< -4.||Across< -3.))continue;
                const FVector Probe=Hint+Forward*Along+Side*Across;FHitResult Hit;
                if(!Mesh->GetWorld()->LineTraceSingleByChannel(Hit,Probe+FVector(0,0,20),Probe-FVector(0,0,20),ECC_Visibility,Query)
                    ||!Hit.GetComponent()||Hit.ImpactNormal.Z<.95||Hit.GetComponent()->Mobility!=EComponentMobility::Static)continue;
                bool Patch=true;for(const FVector D:{Forward,-Forward,Side,-Side}){FHitResult Ht;const FVector P=Hit.ImpactPoint+D;
                    Patch&=Mesh->GetWorld()->LineTraceSingleByChannel(Ht,P+FVector(0,0,3),P-FVector(0,0,3),ECC_Visibility,Query)&&Ht.GetComponent()==Hit.GetComponent()&&Ht.ImpactNormal.Z>.95;}
                if(!Patch)continue;++SurfaceHits;
                const FQuat Local=FRotationMatrix::MakeFromXZ(FingerAxis,-PalmNormal).ToQuat();
                const FQuat Flat=(FRotationMatrix::MakeFromXZ(Forward,Hit.ImpactNormal).ToQuat()*Local.Inverse()).GetNormalized();
                const FQuat Rot=(FQuat(Forward,FMath::DegreesToRadians(Roll))*FQuat(Side,FMath::DegreesToRadians(Tilt))*Flat).GetNormalized();
                FVector Palm=PalmOffset;
                if(Pass)
                {
                    // Use an actual palm surface point, never an imaginary flat
                    // human palm or a fingertip. A tilt may support on its edge.
                    const FVector Into=Rot.UnrotateVector(-Hit.ImpactNormal);double Depth=-1e20,Distance=1e20;
                    for(const FVector& V:PalmSurface)Depth=FMath::Max(Depth,FVector::DotProduct(V,Into));
                    for(const FVector& V:PalmSurface)if(Depth-FVector::DotProduct(V,Into)<.05)
                    {const double D=FVector::DistSquared(V,PalmOffset);if(D<Distance){Distance=D;Palm=V;}}
                }
                const FVector Point=Hit.ImpactPoint+Hit.ImpactNormal*.15;
                const FTransform W(Rot,Point-Rot.RotateVector(Palm));
                if(SurfaceGap(W,Hit.GetComponent(),HandPoses[PoseIndex].Surface)<-.35){++RejectedGeometry;continue;}
                const double Score=FVector::DistSquared(W.GetLocation(),Raw.GetLocation())+.5*(Along*Along+Across*Across)
                    +.25*(Tilt*Tilt+Roll*Roll)+5*FMath::Square(HandPoses[PoseIndex].ThumbAngle-HandPoses[0].ThumbAngle);
                if(Score<Best){Best=Score;BestW=W;BestHit=Hit;BestPose=PoseIndex;BestTilt=FMath::RadiansToDegrees(Flat.AngularDistance(Rot));BestPalm=Palm;}
            }
        }
        Out->SetNumberField(TEXT("surface_candidates"),SurfaceHits);Out->SetNumberField(TEXT("geometry_rejections"),RejectedGeometry);
        if(Best>=1e19){Out->SetStringField(TEXT("error"),TEXT("No collision-clear G1 palm patch on the drop support"));return Out;}
        ContactWrist=BestW;Normal=BestHit.ImpactNormal;Anchor=BestHit.ImpactPoint+Normal*.15;
        ContactHandPose=BestPose;ContactTiltDegrees=BestTilt;ContactPalmOffset=BestPalm;
        Support=BestHit.GetComponent();SupportTransform=Support->GetComponentTransform();ReachStart=Raw;bActive=true;
    }
    if(!Support.IsValid()||!Support->GetComponentTransform().Equals(SupportTransform,.01))
    {Out->SetStringField(TEXT("error"),TEXT("G1 drop support moved or disappeared"));return Out;}
    const FVector RawPalm=Raw.GetLocation()+Raw.GetRotation().RotateVector(ContactPalmOffset);
    FTransform Goal=ContactWrist;
    if(T<H.Plant)
    {
        const float U=FMath::Clamp((T-Begin)/(H.Plant-Begin),0.f,1.f),W=Ease(U);
        const FVector Start=ReachStart.GetLocation()+ReachStart.GetRotation().RotateVector(ContactPalmOffset);
        const FVector P=FMath::Lerp(Start,Anchor,W)+Normal*(4.f*16.f*U*U*(1-U)*(1-U));
        Goal.SetRotation(FQuat::Slerp(ReachStart.GetRotation(),ContactWrist.GetRotation(),W).GetNormalized());
        Goal.SetLocation(P-Goal.GetRotation().RotateVector(ContactPalmOffset));
    }
    else if(T>H.Release)
    {
        const float U=FMath::Clamp((T-H.Release)/(End-H.Release),0.f,1.f);
        const float W=Ease(U);const FVector P=FMath::Lerp(Anchor,RawPalm,W)+Normal*(8.f*FMath::Sin(PI*U));
        Goal.SetRotation(FQuat::Slerp(ContactWrist.GetRotation(),Raw.GetRotation(),W).GetNormalized());
        Goal.SetLocation(P-Goal.GetRotation().RotateVector(ContactPalmOffset));
    }
    const FVector OriginalReleaseGoal=Goal.GetLocation();
    auto AdvanceReleaseGoal=[&]()
    {
        if(T<=H.Release)return;
        double Reach=0.;for(int I=1;I<7;++I)Reach+=Arm.Local[I].GetTranslation().Size()*Arm.Base.GetScale3D().GetAbsMax();
        const FVector Shoulder=(Arm.Local[0]*Arm.Base).GetLocation();
        const double Radius=FMath::Max(1.,Reach-4.*(1.-Ease((T-H.Release)/(End-H.Release))));
        const FVector ToShoulder=Shoulder-Goal.GetLocation();
        const double Along=FVector::DotProduct(ToShoulder,Forward);
        const double SideSq=FMath::Max(0.,ToShoulder.SizeSquared()-Along*Along);
        if(Along>0.&&ToShoulder.SizeSquared()>Radius*Radius)
            Goal.AddToTranslation(Forward*FMath::Max(0.,Along-FMath::Sqrt(FMath::Max(0.,Radius*Radius-SideSq))));
    };
    // Release reach is resolved before asking the body to compensate, so the
    // body does not crouch to chase an obsolete support anchor during exit.
    AdvanceReleaseGoal();
    {
        // Bounded reuse of the existing solver, only if the adapted robot palm
        // lies outside the authored arm's reach. Feet stay at this frame's
        // world poses; root XY/rotation and source animation are not changed.
        double Reach=0.;for(int I=1;I<7;++I)Reach+=Arm.Local[I].GetTranslation().Size()*Arm.Base.GetScale3D().GetAbsMax();
        ReachBody.SimpleRootHeightFloorCm=-6.;
        ReachBody.HandReachBands[0].bEnabled=true;ReachBody.HandReachBands[0].GoalWorld=Goal.GetLocation();
        ReachBody.HandReachBands[0].MinimumCm=0.;ReachBody.HandReachBands[0].MaximumCm=Reach-1.;
        const float Offsets[2]={0,0},Minimum[2]={0,0};
        const FVector Before=Mesh->GetSocketLocation(TEXT("pelvis"));
        const auto Body=ReachBody.Solve(Mesh,Offsets,Minimum,Dt,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,true,nullptr,true);
        Vec(Out,TEXT("reach_body_offset_cm"),Mesh->GetSocketLocation(TEXT("pelvis"))-Before);
        Out->SetObjectField(TEXT("reach_body"),Body);
        Arm.Base=Mesh->GetSocketTransform(Mesh->GetBoneName(Ref.GetParentIndex(Chain.Joints[0].Bone)),RTS_World);
    }
    double ThumbWeight=T<H.Plant?Ease((T-Begin)/(H.Plant-Begin)):(T>H.Release?1.-Ease((T-H.Release)/(End-H.Release)):1.);
    double ThumbAngle=HandPoses[0].ThumbAngle,ThumbSpread=0.;
    if(ContactHandPose>0)
    {
        const FQuat SD=(ThumbSpreadRest.Inverse()*Mesh->BoneSpaceTransforms[ThumbSpreadBone].GetRotation()).GetNormalized();
        const double RawSpread=FMath::UnwindRadians(2*FMath::Atan2(FVector::DotProduct(FVector(SD.X,SD.Y,SD.Z),ThumbSpreadAxis),SD.W));
        ThumbSpread=FMath::Clamp(FMath::Lerp(RawSpread,HandPoses[ContactHandPose].ThumbSpread,ThumbWeight),-1.04719755,1.04719755);
        Mesh->BoneSpaceTransforms[ThumbSpreadBone].SetRotation((ThumbSpreadRest*FQuat(ThumbSpreadAxis,ThumbSpread)).GetNormalized());
        const FQuat D=(ThumbRest.Inverse()*Mesh->BoneSpaceTransforms[ThumbBone].GetRotation()).GetNormalized();
        const double RawAngle=FMath::UnwindRadians(2*FMath::Atan2(FVector::DotProduct(FVector(D.X,D.Y,D.Z),ThumbAxis),D.W));
        ThumbAngle=FMath::Clamp(FMath::Lerp(RawAngle,HandPoses[ContactHandPose].ThumbAngle,ThumbWeight),-.61086523,1.04719755);
        Mesh->BoneSpaceTransforms[ThumbBone].SetRotation((ThumbRest*FQuat(ThumbAxis,ThumbAngle)).GetNormalized());
    }
    TArray<FVector> CurrentSurface=HandSurface;
    if(ContactHandPose>0)
    {
        Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
        CurrentSurface=Extremes(MeasureHand(Mesh),FingerAxis,AcrossAxis,PalmNormal);
    }
    {
        Arm.ContactOffset=ContactPalmOffset;
        Arm.OrientationWeightCm=5.;
        Arm.Penetration=[&](const FTransform& W){return FMath::Max(0.,.10-SurfaceGap(W,Support.Get(),CurrentSurface));};
    }
    if(T>H.Release)
    {
        // Once support has ended, an anchor-to-animation blend can lag behind
        // a faster descent. Move only an unreachable release goal along the
        // exit direction; keep the entire hand above the support until clear.
        for(int Iter=0;Iter<4;++Iter)
        {
            AdvanceReleaseGoal();
            const double Gap=SurfaceGap(Goal,Support.Get(),CurrentSurface);
            if(Gap<.15)Goal.AddToTranslation(Normal*(.15-Gap));
        }
        Vec(Out,TEXT("release_reach_adjustment_cm"),Goal.GetLocation()-OriginalReleaseGoal);
    }
    Arm.Solve(Goal,bHasPrevious?Previous:Arm.Raw);
    // A second authored-pose seed avoids retaining an elbow branch that became
    // blocked as the source turns. Both seeds obey the same native/rate bounds.
    FArm Alternate=Arm;for(int I=0;I<7;++I)Alternate.Q[I]=FMath::Clamp(Arm.Raw[I],Arm.Low[I],Arm.High[I]);
    Alternate.Solve(Goal,bHasPrevious?Previous:Arm.Raw);
    if(Alternate.Cost(Alternate.Q,Goal)<Arm.Cost(Arm.Q,Goal))Arm=Alternate;
    const FTransform Solved=Arm.FK(Arm.Q);const double PositionError=FVector::Dist(Solved.GetLocation(),Goal.GetLocation());
    const double AngleError=FMath::RadiansToDegrees(Solved.GetRotation().AngularDistance(Goal.GetRotation()));
    Out->SetNumberField(TEXT("predicted_surface_gap_cm"),SurfaceGap(Solved,Support.Get(),CurrentSurface));
    Out->SetNumberField(TEXT("goal_surface_gap_cm"),SurfaceGap(Goal,Support.Get(),CurrentSurface));
    TArray<TSharedPtr<FJsonValue>> JointDebug;
    for(int I=0;I<7;++I){auto J=MakeShared<FJsonObject>();J->SetNumberField(TEXT("raw"),Arm.Raw[I]);J->SetNumberField(TEXT("solved"),Arm.Q[I]);J->SetNumberField(TEXT("low"),Arm.Low[I]);J->SetNumberField(TEXT("high"),Arm.High[I]);JointDebug.Add(MakeShared<FJsonValueObject>(J));}
    Out->SetArrayField(TEXT("arm_joints"),JointDebug);
    double MaxStep=0,LimitError=0;
    for(int I=0;I<7;++I)
    {
        const auto& J=Chain.Joints[I];if(bHasPrevious)MaxStep=FMath::Max(MaxStep,FMath::Abs(Arm.Q[I]-Previous[I]));
        LimitError=FMath::Max(LimitError,FMath::Max(J.Min-Arm.Q[I],Arm.Q[I]-J.Max));
        Mesh->BoneSpaceTransforms[J.Bone].SetRotation((J.Rest*FQuat(J.Axis,Arm.Q[I])).GetNormalized());Previous[I]=Arm.Q[I];
    }
    Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();bHasPrevious=true;LastTime=T;
    const auto Visible=Mesh->GetSocketTransform(TEXT("left_wrist_yaw_link"),RTS_World);
    const FVector VisiblePalm=Visible.GetLocation()+Visible.GetRotation().RotateVector(ContactPalmOffset);
    Out->SetBoolField(TEXT("applied"),true);Out->SetBoolField(TEXT("contact_satisfied"),PositionError<.35&&AngleError<1.5);
    Out->SetNumberField(TEXT("palm_target_error_cm"),FVector::Distance(VisiblePalm,Goal.GetLocation()+Goal.GetRotation().RotateVector(ContactPalmOffset)));
    Out->SetBoolField(TEXT("support_phase"),T>=H.Plant&&T<=H.Release);
    Out->SetNumberField(TEXT("position_error_cm"),PositionError);Out->SetNumberField(TEXT("orientation_error_degrees"),AngleError);
    Out->SetNumberField(TEXT("palm_normal_dot_surface"),FVector::DotProduct(Visible.GetRotation().RotateVector(PalmNormal),Normal));
    Out->SetNumberField(TEXT("surface_gap_cm"),SurfaceGap(Visible,Support.Get(),ContactHandPose>0?Extremes(MeasureHand(Mesh),FingerAxis,AcrossAxis,PalmNormal):HandSurface));
    Out->SetNumberField(TEXT("max_joint_step_degrees"),FMath::RadiansToDegrees(MaxStep));
    Out->SetNumberField(TEXT("joint_limit_error_degrees"),FMath::RadiansToDegrees(FMath::Max(0.,LimitError)));
    Out->SetNumberField(TEXT("authored_axis_error_degrees"),FMath::RadiansToDegrees(AxisError));
    Vec(Out,TEXT("palm_world"),VisiblePalm);Vec(Out,TEXT("support_world"),Anchor);Vec(Out,TEXT("palm_offset_local"),ContactPalmOffset);
    Vec(Out,TEXT("palm_normal_local"),PalmNormal);Vec(Out,TEXT("goal_wrist_world"),Goal.GetLocation());
    Out->SetBoolField(TEXT("adapted_support_hand"),ContactHandPose>0);
    Out->SetNumberField(TEXT("support_palm_tilt_degrees"),ContactTiltDegrees);
    Out->SetNumberField(TEXT("thumb_spread_degrees"),FMath::RadiansToDegrees(ThumbSpread));
    Out->SetNumberField(TEXT("thumb_angle_degrees"),FMath::RadiansToDegrees(ThumbAngle));
    Out->SetNumberField(TEXT("thumb_blend_weight"),ThumbWeight);
    return Out;
}
