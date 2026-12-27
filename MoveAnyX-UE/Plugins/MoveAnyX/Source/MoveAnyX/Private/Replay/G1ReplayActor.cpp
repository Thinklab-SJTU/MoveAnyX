#include "G1ReplayActor.h"
#include "Algo/Find.h"
#include "Animation/AnimSequence.h"
#include "HumanoidRig.h"
#include "NavigationFootLock.h"
#include "NavigationFootSurface.h"
#include "EgoLocomotionCatalog.h"
#include "EgoDropTypes.h"
#include "PoseSearch/PoseSearchDatabase.h"
#include "TwoBoneIK.h"
#include "Components/SceneComponent.h"
#include "Components/PoseableMeshComponent.h"
#include "ReplayPoseableMeshComponent.h"
#include "Components/PrimitiveComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Rendering/PositionVertexBuffer.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"
#include "ProceduralMeshComponent.h"
#include "Misc/FileHelper.h"
#include "Misc/Base64.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Dom/JsonObject.h"

namespace
{
// The interaction props include open chairs and tables. Their bounding box is
// not a graspable surface. Contact calibration uses the displayed triangles.
bool ClosestPropSurface(UProceduralMeshComponent* Prop,const FVector& Point,FVector& Closest)
{
    if(!Prop)return false;
    double Best=TNumericLimits<double>::Max();
    for(int32 Section=0;Section<Prop->GetNumSections();++Section)
    {
        const FProcMeshSection* Part=Prop->GetProcMeshSection(Section);
        if(!Part)continue;
        for(int32 I=0;I+2<Part->ProcIndexBuffer.Num();I+=3)
        {
            const FVector A=Part->ProcVertexBuffer[Part->ProcIndexBuffer[I]].Position;
            const FVector B=Part->ProcVertexBuffer[Part->ProcIndexBuffer[I+1]].Position;
            const FVector C=Part->ProcVertexBuffer[Part->ProcIndexBuffer[I+2]].Position;
            if(FVector::CrossProduct(B-A,C-A).SizeSquared()<1.e-12)continue;
            const FVector Candidate=FMath::ClosestPointOnTriangleToPoint(Point,A,B,C);
            const double Distance=FVector::DistSquared(Point,Candidate);
            if(Distance<Best){Best=Distance;Closest=Candidate;}
        }
    }
    return Best<TNumericLimits<double>::Max();
}
FName ReplayLandmark(const UPoseableMeshComponent* Mesh, FName Role)
{
    const USkeletalMesh* Asset = Mesh ? Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()) : nullptr;
    return Asset ? HumanoidRig::ResolveBone(*Asset, Role) : NAME_None;
}

bool ReadCarryingBody(const UPoseableMeshComponent* Mesh, FVector& Body)
{
    const FName Pelvis=ReplayLandmark(Mesh,TEXT("pelvis"));
    const FName Left=ReplayLandmark(Mesh,TEXT("left_shoulder"));
    const FName Right=ReplayLandmark(Mesh,TEXT("right_shoulder"));
    if(Pelvis.IsNone()||Left.IsNone()||Right.IsNone())return false;
    // Independent wrist corrections do not contribute to the carrier.
    Body=0.40*Mesh->GetSocketTransform(Pelvis,RTS_Actor).GetLocation()
        +0.30*(Mesh->GetSocketTransform(Left,RTS_Actor).GetLocation()
            +Mesh->GetSocketTransform(Right,RTS_Actor).GetLocation());
    return true;
}

// Derive the import up-axis from the standing bind skeleton. Sampling the
// moving clip here would incorrectly straighten crouching or prone actions.
FQuat BindPoseUpright(const USkeletalMesh& Asset)
{
    const FReferenceSkeleton& Ref = Asset.GetRefSkeleton();
    FVector Up = FVector::ZeroVector;
    for (const bool Left : {true, false})
    {
        const auto Leg = HumanoidRig::ResolveLeg(Asset, Left);
        const auto Position = [&](FName Name)
        {
            FTransform Pose = FTransform::Identity;
            for (int32 Index = Ref.FindBoneIndex(Name); Index != INDEX_NONE; Index = Ref.GetParentIndex(Index))
                Pose *= Ref.GetRefBonePose()[Index];
            return Pose.GetLocation();
        };
        if (!Leg.Hip.IsNone() && !Leg.Ankle.IsNone())
            Up += Position(Leg.Hip) - Position(Leg.Ankle);
    }
    if (!Up.Normalize()) return FQuat::Identity;
    const int32 Axis = Up.GetAbsMax() == FMath::Abs(Up.Z) ? 2 : (FMath::Abs(Up.X) > FMath::Abs(Up.Y) ? 0 : 1);
    FVector ImportUp = FVector::ZeroVector;
    ImportUp[Axis] = FMath::Sign(Up[Axis]);
    if (ImportUp.Z < 0.) return FQuat(FVector::ForwardVector, PI);
    return FQuat::FindBetweenNormals(ImportUp, FVector::UpVector);
}

bool ReadTrackBasis(const FJsonObject& Track, const USkeletalMesh& Asset, FQuat& Basis)
{
    if (!Track.HasField(TEXT("mesh_to_actor_xyzw")))
    {
        if (Track.HasField(TEXT("embodiment"))) Basis = BindPoseUpright(Asset);
        return true;
    }
    const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
    if (!Track.TryGetArrayField(TEXT("mesh_to_actor_xyzw"), Values) || Values->Num() != 4) return false;
    double Q[4];
    for (int32 Index = 0; Index < 4; ++Index)
        if (!(*Values)[Index]->TryGetNumber(Q[Index]) || !FMath::IsFinite(Q[Index])) return false;
    Basis = FQuat(Q[0], Q[1], Q[2], Q[3]);
    if (!FMath::IsNearlyEqual(Basis.SizeSquared(), 1., 1.e-4)) return false;
    Basis.Normalize();
    return true;
}

// The optional reference records the pelvis in replay space. Compare motion,
// not absolute positions, so the layout offset and the initial stance cancel.
FQuat MatchReferenceBasis(USkeletalMeshComponent& Sampler, FName Pelvis,
    const float* Reference, int32 Stride, int32 Frames, float FPS, FQuat Fallback)
{
    TArray<FVector> Local, Recorded;
    const int32 Count = FMath::Min(Frames, 33);
    if (Count < 2) return Fallback;
    for (int32 I = 0; I < Count; ++I)
    {
        const int32 Frame = int32(int64(I) * (Frames - 1) / (Count - 1));
        Sampler.SetPosition(Frame / FPS, false);
        Sampler.TickAnimation(0.f, false);
        Sampler.RefreshBoneTransforms();
        Local.Add(Sampler.GetSocketTransform(Pelvis, RTS_Component).GetLocation());
        const float* P = Reference + int64(Frame) * Stride;
        Recorded.Emplace(P[0], P[1], P[2]);
    }
    const auto Error = [&](const FQuat& Basis)
    {
        double Sum = 0.;
        for (int32 I = 1; I < Count; ++I)
            Sum += (Basis.RotateVector(Local[I] - Local[0]) - (Recorded[I] - Recorded[0])).SizeSquared();
        return FMath::Sqrt(Sum / (Count - 1));
    };
    FQuat Best = Fallback;
    double BestError = Error(Fallback), NextError = TNumericLimits<double>::Max();
    const FVector Axes[] = {FVector::ForwardVector, FVector::RightVector, FVector::UpVector,
        -FVector::ForwardVector, -FVector::RightVector, -FVector::UpVector};
    for (const FVector& X : Axes)
        for (const FVector& Y : Axes)
        {
            if (FVector::DotProduct(X, Y) != 0.) continue;
            const FQuat Candidate = FRotationMatrix::MakeFromXY(X,Y).ToQuat();
            if (Candidate.Equals(Fallback, 1.e-5)) continue;
            const double E = Error(Candidate);
            if (E < BestError) { NextError = BestError; BestError = E; Best = Candidate; }
            else NextError = FMath::Min(NextError, E);
        }
    // An ambiguous or weak reference must not change the authored heading.
    return BestError + 0.5 < NextError && BestError < 0.5 * NextError ? Best : Fallback;
}

struct FReplayArmLandmarks
{
    FName Base, Shoulder, Elbow, Wrist;

    FReplayArmLandmarks(const UPoseableMeshComponent* Mesh, bool bLeft)
        : Base(ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("shoulder_base")))),
          Shoulder(ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("shoulder")))),
          Elbow(ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("elbow")))),
          Wrist(ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("wrist"))))
    {
    }
};

// Use available non-thumb knuckles to estimate the centre of a grasp. A rigid
// end effector can supply a palm or wrist landmark in the same rig profile.
bool HandContactCenter(UPoseableMeshComponent* Mesh, bool bLeft, FVector& Center)
{
    Center = FVector::ZeroVector;
    TArray<FName,TInlineAllocator<4>> Knuckles;
    for (const TCHAR* Role : {TEXT("index1"),TEXT("middle1"),TEXT("ring1"),TEXT("pinky1")})
    {
        const FName Bone = ReplayLandmark(Mesh,HumanoidRig::SidedRole(bLeft,Role));
        if (!Bone.IsNone()) Knuckles.AddUnique(Bone);
    }
    if (!Knuckles.IsEmpty())
    {
        for (FName Bone : Knuckles) Center += Mesh->GetSocketTransform(Bone,RTS_Actor).GetLocation();
        Center /= Knuckles.Num();
        return true;
    }
    for (const TCHAR* Role : {TEXT("palm"),TEXT("wrist")})
    {
        const FName Bone = ReplayLandmark(Mesh,HumanoidRig::SidedRole(bLeft,Role));
        if (!Bone.IsNone())
        {
            Center = Mesh->GetSocketTransform(Bone,RTS_Actor).GetLocation();
            return true;
        }
    }
    return false;
}

double HandContactPoseWeight(const double Confidence)
{
    return FMath::SmoothStep(0.5,1.0,FMath::Clamp(Confidence,0.0,1.0));
}

void SetVisible(USceneComponent* Component,const bool bVisible)
{
    Component->SetVisibility(bVisible,true);
    if(UPrimitiveComponent* Primitive=Cast<UPrimitiveComponent>(Component))
        Primitive->SetHiddenInGame(!bVisible,true);
}

FTransform SamplePackedTransform(const TArray<uint8>& Bytes,const int32 Frames,
    const int32 Parts,const int32 Part,const float Frame)
{
    const int32 Lower=FMath::Clamp(FMath::FloorToInt(Frame),0,Frames-1);
    const int32 Upper=FMath::Min(Lower+1,Frames-1);
    const float Alpha=FMath::Clamp(Frame-Lower,0.0f,1.0f);
    const float* Data=reinterpret_cast<const float*>(Bytes.GetData());
    const float* A=Data+(int64(Lower)*Parts+Part)*7;
    const float* B=Data+(int64(Upper)*Parts+Part)*7;
    FQuat Q0(A[3],A[4],A[5],A[6]); FQuat Q1(B[3],B[4],B[5],B[6]);
    Q0.Normalize(); Q1.Normalize();
    return FTransform(FQuat::Slerp(Q0,Q1,Alpha).GetNormalized(),
        FMath::Lerp(FVector(A[0],A[1],A[2]),FVector(B[0],B[1],B[2]),Alpha));
}

bool BindGaitLegs(const USkeletalMesh& Mesh, TArray<FName>& Bones, TArray<FName>& Feet)
{
    Bones.Reset();
    Feet.Reset();
    const FReferenceSkeleton& Ref = Mesh.GetRefSkeleton();
    const auto Left = HumanoidRig::ResolveLeg(Mesh, true);
    const auto Right = HumanoidRig::ResolveLeg(Mesh, false);
    if (!Left.IsValid() || !Right.IsValid()) return false;
    // Include serial hip axes above the semantic hip, stopping before the common pelvis.
    const int32 RightFoot = Ref.FindBoneIndex(Right.Foot);
    int32 Shared = Ref.FindBoneIndex(Left.Foot);
    while (Shared != INDEX_NONE && !Ref.BoneIsChildOf(RightFoot, Shared))
        Shared = Ref.GetParentIndex(Shared);
    if (Shared == INDEX_NONE) return false;
    for (const auto& Leg : {Left, Right})
    {
        if (!Ref.BoneIsChildOf(Ref.FindBoneIndex(Leg.Hip), Shared)) return false;
        for (int32 I = Ref.FindBoneIndex(Leg.Foot); I != Shared; I = Ref.GetParentIndex(I))
            Bones.Add(Ref.GetBoneName(I));
        Feet.AddUnique(Leg.Ankle);
        Feet.AddUnique(Leg.Foot);
    }
    return true;
}

bool MeasureAnimationTravel(const USkeletalMesh& Mesh, const UAnimSequence& Clip,
    const FQuat& Basis, float& Yaw, float& Speed)
{
    const double Duration = Clip.GetPlayLength();
    if (Duration <= KINDA_SMALL_NUMBER) return false;
    for (const FName Root : HumanoidRig::ResolveMotionRootCandidates(Mesh))
    {
        FTransform Start, End;
        if (!HumanoidRig::SampleBoneComponent(Clip, Root, 0., Start) ||
            !HumanoidRig::SampleBoneComponent(Clip, Root, Duration, End)) continue;
        const FVector Delta = Basis.RotateVector(End.GetLocation() - Start.GetLocation());
        if (Delta.ContainsNaN() || Delta.Size2D() <= 1.) continue;
        Yaw = Delta.Rotation().Yaw;
        Speed = Delta.Size2D() / Duration;
        return true;
    }
    return false;
}

float MeasureSkeletalStrideSpeed(USkeletalMeshComponent* Sampler,UAnimSequence* Animation,
    const FQuat& ComponentRotation)
{
    if(!Sampler||!Animation||Animation->GetPlayLength()<=0.0f)return 0.0f;
    const USkeletalMesh& Mesh = *Sampler->GetSkeletalMeshAsset();
    const TArray<FName> Feet = { HumanoidRig::ResolveLeg(Mesh, true).Ankle,
        HumanoidRig::ResolveLeg(Mesh, false).Ankle };
    const FName Pelvis = HumanoidRig::ResolveBone(*Sampler->GetSkeletalMeshAsset(), TEXT("pelvis"));
    if (Pelvis.IsNone()) return 0.f;
    const FReferenceSkeleton& Ref=Sampler->GetSkeletalMeshAsset()->GetRefSkeleton();
    FTransform NeutralPelvis=FTransform::Identity;
    for(int32 Bone=Ref.FindBoneIndex(Pelvis);Bone!=INDEX_NONE;Bone=Ref.GetParentIndex(Bone))
        NeutralPelvis*=Ref.GetRefBonePose()[Bone];
    const FQuat NeutralRotation=(ComponentRotation*NeutralPelvis.GetRotation()).GetNormalized();
    constexpr int32 Samples=121;
    TArray<TArray<FVector>> Positions;Positions.SetNum(Feet.Num());
    const double Step=Animation->GetPlayLength()/(Samples-1);
    for(int32 Frame=0;Frame<Samples;++Frame)
    {
        Sampler->SetPosition(Frame*Step,false);Sampler->TickAnimation(0.0f,false);Sampler->RefreshBoneTransforms();
        const FTransform Root=Sampler->GetSocketTransform(Pelvis,RTS_Component);
        for(int32 Side=0;Side<Feet.Num();++Side)
            Positions[Side].Add(NeutralRotation.RotateVector(Root.GetRotation().UnrotateVector(
                Sampler->GetSocketTransform(Feet[Side],RTS_Component).GetLocation()-Root.GetLocation())));
    }
    TArray<double> Speeds;
    for(const auto& Track:Positions)
    {
        double Low=TNumericLimits<double>::Max(),High=-Low;
        for(const auto& P:Track){Low=FMath::Min(Low,P.Z);High=FMath::Max(High,P.Z);}
        const double StanceHeight=Low+FMath::Max(1.0,0.25*(High-Low));
        for(int32 Frame=1;Frame+1<Track.Num();++Frame)
        {
            if(Track[Frame].Z>StanceHeight)continue;
            const double Speed=(Track[Frame+1]-Track[Frame-1]).Size2D()/(2.0*Step);
            if(Speed>1.0&&Speed<500.0&&FMath::IsFinite(Speed))Speeds.Add(Speed);
        }
    }
    if(Speeds.Num()<6)return 0.0f;
    Speeds.Sort();return static_cast<float>(Speeds[Speeds.Num()/2]);
}

bool SolveLegToWorldAnchor(UPoseableMeshComponent* Mesh,
    const FName HipName,const FName KneeName,const FName AnkleName,
    const FTransform& AnchorWorld)
{
    USkeletalMesh* Asset=Mesh?Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()):nullptr;
    if(!Asset||AnchorWorld.ContainsNaN())return false;
    const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
    const int32 HipIndex=Mesh->GetBoneIndex(HipName);
    const int32 KneeIndex=Mesh->GetBoneIndex(KneeName);
    const int32 AnkleIndex=Mesh->GetBoneIndex(AnkleName);
    if(HipIndex==INDEX_NONE||KneeIndex==INDEX_NONE||AnkleIndex==INDEX_NONE
        ||!Ref.BoneIsChildOf(KneeIndex,HipIndex)||!Ref.BoneIsChildOf(AnkleIndex,KneeIndex))
        return false;
    FTransform HipCS=Mesh->GetSocketTransform(HipName,RTS_Component);
    FTransform KneeCS=Mesh->GetSocketTransform(KneeName,RTS_Component);
    FTransform AnkleCS=Mesh->GetSocketTransform(AnkleName,RTS_Component);
    const FTransform AuthoredHipCS=HipCS;
    const FTransform AuthoredKneeCS=KneeCS;
    const FTransform AuthoredAnkleCS=AnkleCS;
    const FVector TargetCS=Mesh->GetComponentTransform().InverseTransformPosition(
        AnchorWorld.GetLocation());
    const FVector Aim=(TargetCS-HipCS.GetLocation()).GetSafeNormal();
    if(Aim.IsNearlyZero())return false;
    FVector Pole=KneeCS.GetLocation()-HipCS.GetLocation();
    Pole-=Aim*FVector::DotProduct(Pole,Aim);
    if(!Pole.Normalize())
    {
        Pole=FVector::CrossProduct(Aim,FVector::UpVector);
        if(!Pole.Normalize())Pole=FVector::RightVector;
    }
    const double UpperLength=(KneeCS.GetLocation()-HipCS.GetLocation()).Size();
    const double LowerLength=(AnkleCS.GetLocation()-KneeCS.GetLocation()).Size();
    const FVector JointTarget=HipCS.GetLocation()
        +Pole*(UpperLength+LowerLength);
    AnimationCore::SolveTwoBoneIK(HipCS,KneeCS,AnkleCS,JointTarget,TargetCS,
        false,1.0f,1.0f);
    const FVector AuthoredUpper=(AuthoredKneeCS.GetLocation()
        -AuthoredHipCS.GetLocation()).GetSafeNormal();
    const FVector SolvedUpper=(KneeCS.GetLocation()
        -HipCS.GetLocation()).GetSafeNormal();
    const FVector AuthoredLower=(AuthoredAnkleCS.GetLocation()
        -AuthoredKneeCS.GetLocation()).GetSafeNormal();
    const FVector SolvedLower=(AnkleCS.GetLocation()
        -KneeCS.GetLocation()).GetSafeNormal();
    if(!AuthoredUpper.IsNearlyZero()&&!SolvedUpper.IsNearlyZero())
        HipCS.SetRotation((FQuat::FindBetweenNormals(AuthoredUpper,SolvedUpper)
            *AuthoredHipCS.GetRotation()).GetNormalized());
    if(!AuthoredLower.IsNearlyZero()&&!SolvedLower.IsNearlyZero())
        KneeCS.SetRotation((FQuat::FindBetweenNormals(AuthoredLower,SolvedLower)
            *AuthoredKneeCS.GetRotation()).GetNormalized());
    AnkleCS.SetRotation((Mesh->GetComponentQuat().Inverse()
        *AnchorWorld.GetRotation()).GetNormalized());
    const int32 HipParent=Ref.GetParentIndex(HipIndex);
    const FTransform ParentCS=HipParent!=INDEX_NONE
        ?Mesh->GetSocketTransform(Ref.GetBoneName(HipParent),RTS_Component)
        :FTransform::Identity;
    Mesh->BoneSpaceTransforms[HipIndex].SetRotation(
        HipCS.GetRelativeTransform(ParentCS).GetRotation());
    const FTransform KneeParent=Mesh->GetSocketTransform(Ref.GetBoneName(Ref.GetParentIndex(KneeIndex)),RTS_Component);
    const FTransform AnkleParent=Mesh->GetSocketTransform(Ref.GetBoneName(Ref.GetParentIndex(AnkleIndex)),RTS_Component);
    Mesh->BoneSpaceTransforms[KneeIndex].SetRotation(NavigationFootLock::SolvedLocalTransform(
        KneeCS,KneeParent,AuthoredHipCS,HipCS).GetRotation());
    Mesh->BoneSpaceTransforms[AnkleIndex].SetRotation(NavigationFootLock::SolvedLocalTransform(
        AnkleCS,AnkleParent,AuthoredKneeCS,KneeCS).GetRotation());
    Mesh->MarkRefreshTransformDirty();
    Mesh->RefreshBoneTransforms();
    return true;
}
}

bool AG1ReplayActor::SemanticPalmFrame(UPoseableMeshComponent* Mesh, bool bLeft, FQuat& Rotation) const
{
    const USkeletalMesh* Asset = Mesh ? Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()) : nullptr;
    if (!Asset) return false;
    const FName Wrist = ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("wrist")));
    if (Wrist.IsNone()) return false;
    const FTransform WristPose = Mesh->GetSocketTransform(Wrist, RTS_Actor);
    const FName Index = ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("index1")));
    const FName Middle = ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("middle1")));
    if (!Index.IsNone() && !Middle.IsNone())
    {
        const FVector I = Mesh->GetSocketTransform(Index, RTS_Actor).GetLocation();
        const FVector M = Mesh->GetSocketTransform(Middle, RTS_Actor).GetLocation();
        const FVector Forward = ((I+M)*0.5 - WristPose.GetLocation()).GetSafeNormal();
        const FVector Across = (I-M) - Forward*FVector::DotProduct(I-M, Forward);
        if (!Forward.IsNearlyZero() && !Across.IsNearlyZero())
        {
            Rotation = FRotationMatrix::MakeFromXY(Forward, Across).ToQuat().GetNormalized();
            return true;
        }
    }
    // Rigid hands use a basis measured in the reference mesh once per wrist.
    FRigidPalmFrame& Frame = RigidPalmFrames[Mesh == TargetSkeletalMesh ? 1 : 0][bLeft ? 0 : 1];
    if (Frame.Mesh.Get() != Asset || Frame.Wrist != Wrist)
    {
        Frame.Mesh = Asset;
        Frame.Wrist = Wrist;
        Frame.BasisInWrist.Reset();
        FVector Fingers, Normal;
        if (HumanoidRig::ResolveRigidHandAxes(*Asset, Wrist, bLeft, Fingers, Normal))
        {
            const FVector Across = FVector::CrossProduct(Fingers, Normal) * (bLeft ? 1.0 : -1.0);
            Frame.BasisInWrist = FRotationMatrix::MakeFromXY(Fingers, Across).ToQuat().GetNormalized();
        }
    }
    if (!Frame.BasisInWrist.IsSet()) return false;
    Rotation = (WristPose.GetRotation() * Frame.BasisInWrist.GetValue()).GetNormalized();
    return true;
}

AG1ReplayActor::AG1ReplayActor()
{
    PrimaryActorTick.bCanEverTick=false;
    RootComponent=CreateDefaultSubobject<USceneComponent>(TEXT("ReplayRoot"));
    SourceSkeletalMesh=CreateDefaultSubobject<UReplayPoseableMeshComponent>(TEXT("SMPLXSkeletalMesh"));
    SourceSkeletalMesh->SetupAttachment(RootComponent);
    SourceSkeletalMesh->ComponentTags.Add(TEXT("WalkAnywhere.Skeletal.SMPLX"));
    SourceSkeletalMesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    TargetSkeletalMesh=CreateDefaultSubobject<UReplayPoseableMeshComponent>(TEXT("G1SkeletalMesh"));
    TargetSkeletalMesh->SetupAttachment(RootComponent);
    TargetSkeletalMesh->ComponentTags.Add(TEXT("WalkAnywhere.Skeletal.G1"));
    TargetSkeletalMesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    SourceSamplerA=CreateDefaultSubobject<USkeletalMeshComponent>(TEXT("SMPLXSamplerA"));
    SourceSamplerB=CreateDefaultSubobject<USkeletalMeshComponent>(TEXT("SMPLXSamplerB"));
    TargetSamplerA=CreateDefaultSubobject<USkeletalMeshComponent>(TEXT("G1SamplerA"));
    TargetSamplerB=CreateDefaultSubobject<USkeletalMeshComponent>(TEXT("G1SamplerB"));
    SourceLocomotionSampler=CreateDefaultSubobject<USkeletalMeshComponent>(TEXT("SMPLXLocomotionSampler"));
    TargetLocomotionSampler=CreateDefaultSubobject<USkeletalMeshComponent>(TEXT("G1LocomotionSampler"));
    for(USkeletalMeshComponent* Sampler:{SourceSamplerA,SourceSamplerB,TargetSamplerA,TargetSamplerB,SourceLocomotionSampler,TargetLocomotionSampler})
    {
        Sampler->SetupAttachment(RootComponent);
        Sampler->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Sampler->SetVisibility(false,true);
        Sampler->SetHiddenInGame(true,true);
        Sampler->SetRenderInMainPass(false);
        Sampler->SetRenderInDepthPass(false);
    }
    Ground=CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("ReplayGround"));
    Ground->SetupAttachment(RootComponent);
    MakeMesh(Ground,{FVector(-10000,-10000,0),FVector(10000,-10000,0),FVector(10000,10000,0),FVector(-10000,10000,0)},{0,1,2,0,2,3});
    SetVisible(Ground,false);
    for(const TCHAR* Name:{TEXT("SMPLXFirstPerson"),TEXT("SMPLXThirdPerson"),TEXT("G1FirstPerson"),TEXT("G1ThirdPerson")})
    {
        USceneComponent* Mount=CreateDefaultSubobject<USceneComponent>(Name);
        Mount->SetupAttachment(RootComponent); CameraMounts.Add(Mount);
    }
}

bool AG1ReplayActor::Fail(const FString& Message){Error=Message; return false;}

void AG1ReplayActor::MakeMesh(UProceduralMeshComponent* Mesh,const TArray<FVector>& V,const TArray<int32>& T)
{
    // Replay manifests store an outward geometric normal for each triangle in
    // UE coordinates. ProceduralMesh uses the opposite index winding for its
    // rendered front face, so keep the outward normal but reverse the render
    // indices. Duplicate triangle vertices so a cuboid keeps flat face normals;
    // averaging its three faces at each shared corner creates misleading dark
    // diagonal shading.
    TArray<FVector> RenderVertices;
    TArray<int32> RenderTriangles;
    TArray<FVector> N;
    TArray<FVector2D> UV;
    RenderVertices.Reserve(T.Num()); RenderTriangles.Reserve(T.Num());
    N.Reserve(T.Num()); UV.Reserve(T.Num());
    for(int32 I=0;I<T.Num();I+=3)
    {
        const FVector Normal=FVector::CrossProduct(
            V[T[I+1]]-V[T[I]],V[T[I+2]]-V[T[I]]).GetSafeNormal();
        const int32 Base=RenderVertices.Num();
        for(int32 K=0;K<3;++K)
        {
            RenderVertices.Add(V[T[I+K]]);
            N.Add(Normal);
            UV.Add(FVector2D::ZeroVector);
        }
        RenderTriangles.Add(Base);
        RenderTriangles.Add(Base+2);
        RenderTriangles.Add(Base+1);
    }
    Mesh->SetMobility(EComponentMobility::Movable); Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Mesh->CreateMeshSection(0,RenderVertices,RenderTriangles,N,UV,TArray<FColor>(),TArray<FProcMeshTangent>(),false);
    UMaterialInterface* BaseMaterial=LoadObject<UMaterialInterface>(
        nullptr,TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
    if(!BaseMaterial)
        BaseMaterial=LoadObject<UMaterialInterface>(
            nullptr,TEXT("/Engine/EngineMaterials/DefaultMaterial.DefaultMaterial"));
    if(BaseMaterial)
    {
        UMaterialInstanceDynamic* Material=UMaterialInstanceDynamic::Create(BaseMaterial,Mesh);
        if(Material)
        {
            const FLinearColor Color=Mesh==Ground
                ?FLinearColor(.16f,.16f,.16f,1.f)
                :FLinearColor(.10f,.30f,.52f,1.f);
            Material->SetVectorParameterValue(TEXT("Color"),Color);
            Mesh->SetMaterial(0,Material);
        }
        else Mesh->SetMaterial(0,BaseMaterial);
    }
}

bool AG1ReplayActor::LoadReplayFile(const FString& Path)
{
    SourceFootGrounding=FReplayFootGrounding();
    TargetArticulatedFootGrounding=FReplayFootGrounding();
    TargetFootGrounding=FReplayRobotFootGrounding();
    bReplayRobotPreserveAuthoredArms=false;
    MixamoStairSource=nullptr;TargetMixamoStair=FReplayMixamoStair();
    MixamoDropProfile=nullptr;TargetMixamoDropContact=FReplayMixamoDropContact();
    Frames=0; CurrentFrame=-1; CurrentSampleA=-1.0f; CurrentSampleB=-1.0f; CurrentBlendAlpha=0.0f; SourceLocomotionTimeSeconds=0.0f; SourceLocomotionBlendAlpha=0.0f; GripFullSample=GripReleaseStartSample=GripReleaseEndSample=-1.0; Error.Empty(); ObjectRoles.Empty(); ObjectTransformIndices.Empty(); ObjectLocalCenters.Empty(); ObjectLocalHalfExtents.Empty(); TaskObjectLatchStates.Empty(); TargetBytes.Empty(); CameraMountBytes.Empty(); CameraMountNames.Empty(); CameraBindings.Empty(); SourceCalibrationOffset=FVector::ZeroVector; TaskObjectOffset=FVector::ZeroVector; TaskObjectScaleFromSource=FVector::OneVector; TargetTaskObjectScaleFromSource=FVector::OneVector; bHandDrivenObject=false; bSourceGripContactStarted=false; SourceGripContactSample=-1.0; GripTracks[0].ObjectHandDriveAlpha=GripTracks[1].ObjectHandDriveAlpha=0.0; GripTracks[0].ObjectHandDriveErrorCm=GripTracks[1].ObjectHandDriveErrorCm=0.0;
    for (auto& Support : PickupSupport) Support = FPickupSupport();
    bPickupFootPlantEnabled = true;
    bReplayInitializationComplete=false;
    GripTracks[0].LeftHandState.Reset(); GripTracks[0].RightHandState.Reset();
    GripTracks[1].LeftHandState.Reset(); GripTracks[1].RightHandState.Reset();
    GripTracks[1].bTorsoAuthoredValid=false;
    GripTracks[0].bTorsoAuthoredValid=false;
    GripTracks[0].PreviousTorsoCorrection=FQuat::Identity;
    GripTracks[1].PreviousTorsoCorrection=FQuat::Identity;
    for(auto& Grip : GripTracks) Grip.bNavigationStanceAuthoritative=false;
    bHasSourceGraspReference=false;
    for(UProceduralMeshComponent* Part:ObjectParts)Part->DestroyComponent(); ObjectParts.Empty();
    SourceSkeletalMesh->SetSkinnedAssetAndUpdate(nullptr); TargetSkeletalMesh->SetSkinnedAssetAndUpdate(nullptr);
    for(USkeletalMeshComponent* Sampler:{SourceSamplerA,SourceSamplerB,TargetSamplerA,TargetSamplerB,SourceLocomotionSampler,TargetLocomotionSampler})Sampler->SetSkeletalMesh(nullptr);
    SourceAnimation=nullptr; TargetAnimation=nullptr; SourceLocomotionAnimation=nullptr; TargetLocomotionAnimation=nullptr;
    FString Text; if(!FFileHelper::LoadFileToString(Text,*Path))return Fail(TEXT("Cannot read manifest"));
    TSharedPtr<FJsonObject> J; if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),J)||!J.IsValid())return Fail(TEXT("Invalid manifest JSON"));
    if(J->GetIntegerField(TEXT("version"))!=1)return Fail(TEXT("Unsupported replay version"));
    FString TaskObjectMeshPath;
    J->TryGetStringField(TEXT("task_object_mesh"),TaskObjectMeshPath);
    // Replacing a prop changes geometry and task placement. Both the original
    // and custom-object paths retain the selected baked character animation.
    bPreserveTaskAuthoredPose=!TaskObjectMeshPath.IsEmpty();
    // Follow the native HoiNav object trajectory. Replacement geometry does
    // not authorize hand IK, a new grip, torso reach, or hand-driven refitting.
    bHandDrivenObject=false;
    FString InteractionType;
    J->TryGetStringField(TEXT("hoi_nav_interaction_type"),InteractionType);
    bGroundedObjectInteraction=InteractionType==TEXT("push")||InteractionType==TEXT("pull")
        ||InteractionType==TEXT("drag")||InteractionType==TEXT("shove");
    GroundedInteractionType=InteractionType;
    FString TaskHandPosePolicy;
    J->TryGetStringField(TEXT("task_hand_pose_policy"),TaskHandPosePolicy);
    if (TaskHandPosePolicy == TEXT("authored_animation_v1"))
        bPreserveTaskAuthoredPose = true;
    bObjectRelativePose=TaskHandPosePolicy==TEXT("object_relative_pose_v2");
    bObjectRelativePoseApplied=false;
    if(bObjectRelativePose&&TaskObjectMeshPath.IsEmpty())
        return Fail(TEXT("object_relative_pose_v2 requires a task object and explicit pose packets"));
    // Grounded task geometry and recorded hands are different constraints.
    // Preserve the authored wrist/fingers while solving arm position against
    // the displayed prop; the prop keeps its ground-supported task trajectory.
    if(TaskHandPosePolicy==TEXT("ground_contact_position_v1"))
    {
        if(TaskObjectMeshPath.IsEmpty()||!bGroundedObjectInteraction)
            return Fail(TEXT("ground_contact_position_v1 requires a custom push/pull object"));
        bPreserveTaskAuthoredPose=false;
        bHandDrivenObject=true;
    }
    // A carry grasp owns fixed material contacts. Keep the explicit authored
    // policy available for comparisons and do not change push/pull behavior.
    bContinuousInteractionGrasp=TaskHandPosePolicy==TEXT("interaction_grasp_v2");
    bNativeMotionGrounding=false;
    J->TryGetBoolField(TEXT("native_motion_grounding_v1"),bNativeMotionGrounding);
    bNativeGeometryContact=false;
    J->TryGetBoolField(TEXT("native_object_geometry_preserved"),bNativeGeometryContact);
    const TSharedPtr<FJsonObject>* InteractionGait = nullptr;
    const bool bHasGait = J->TryGetObjectField(TEXT("interaction_locomotion"), InteractionGait);
    for (int32 Track = 0; Track < 2; ++Track)
    {
        GaitCalibration[Track] = {};
        if (bHasGait && (*InteractionGait)->HasField(TEXT("facing_relative_travel_yaw_degrees")))
        {
            double RelativeYaw;
            if (!(*InteractionGait)->TryGetNumberField(TEXT("facing_relative_travel_yaw_degrees"), RelativeYaw)
                || !FMath::IsFinite(RelativeYaw)) return Fail(TEXT("Invalid facing-relative gait yaw"));
            GaitCalibration[Track].FacingRelativeTravelYaw = RelativeYaw;
        }
        const TCHAR* Key = Track == 0 ? TEXT("source_travel_yaw_degrees") : TEXT("target_travel_yaw_degrees");
        if (!bHasGait || !(*InteractionGait)->HasField(Key)) continue;
        double Yaw;
        if (!(*InteractionGait)->TryGetNumberField(Key, Yaw) || !FMath::IsFinite(Yaw))
            return Fail(FString::Printf(TEXT("Invalid gait travel yaw in %s"), Key));
        GaitCalibration[Track].ExpectedTravelYaw = Yaw;
    }
    InteractionContactWeights.Empty(); InteractionSample=0.0;
    for(auto& Pose:InteractionPreviousFinalPose)Pose.Empty();
    for(auto& Pose:InteractionPreviousFinalComponentPose)Pose.Empty();
    for(auto& Pose:GroundedDisplayedLocalPose)Pose.Empty();
    bInteractionPreviousObjectValid[0]=bInteractionPreviousObjectValid[1]=false;
    if(TaskHandPosePolicy==TEXT("carry_grasp_v1")||bContinuousInteractionGrasp)
    {
        if(TaskObjectMeshPath.IsEmpty()||InteractionType!=TEXT("carry"))
            return Fail(TEXT("carry_grasp_v1 requires a custom carry object"));
        bPreserveTaskAuthoredPose=false;
        bHandDrivenObject=true;
    }
    Frames=J->GetIntegerField(TEXT("frames")); FramesPerSecond=J->GetNumberField(TEXT("fps"));
    if(Frames<=0||Frames>100000||FramesPerSecond<=0)return Fail(TEXT("Invalid replay dimensions"));
    if(bContinuousInteractionGrasp)
    {
        const TArray<TSharedPtr<FJsonValue>>* Weights=nullptr;
        if(!J->TryGetArrayField(TEXT("interaction_contact_weights"),Weights)||Weights->Num()!=Frames)
            return Fail(TEXT("interaction_grasp_v2 requires source contact weights for every frame"));
        for(const auto& Value:*Weights)
        {
            const auto& Pair=Value->AsArray();
            if(Pair.Num()!=2)return Fail(TEXT("Interaction contacts must contain left/right weights"));
            const double L=Pair[0]->AsNumber(),R=Pair[1]->AsNumber();
            if(!FMath::IsFinite(L)||!FMath::IsFinite(R)||L<0||L>1||R<0||R>1)
                return Fail(TEXT("Invalid interaction contact weight"));
            InteractionContactWeights.Add(FVector2D(L,R));
        }
    }
    // HiPHI exports semantic action phases. They are the time authority for a
    // stable grasp: approach/lift fades the arm correction in, carry holds it,
    // and place fades it out. Geometry/contact tests only choose the fixed
    // surface anchor; they must not toggle the constraint every frame.
    const TSharedPtr<FJsonObject>* HoiPhases=nullptr;
    if(J->TryGetObjectField(TEXT("hoi_nav_phases"),HoiPhases)
        &&HoiPhases&&HoiPhases->IsValid())
    {
        const TArray<TSharedPtr<FJsonValue>>* Carry=nullptr;
        const TArray<TSharedPtr<FJsonValue>>* Place=nullptr;
        if((*HoiPhases)->TryGetArrayField(TEXT("carry"),Carry)
            &&Carry&&Carry->Num()==2)
        {
            GripFullSample=(*Carry)[0]->AsNumber();
            GripReleaseStartSample=(*Carry)[1]->AsNumber();
        }
        if((*HoiPhases)->TryGetArrayField(TEXT("place"),Place)
            &&Place&&Place->Num()==2)
            GripReleaseEndSample=(*Place)[1]->AsNumber();
        if(!FMath::IsFinite(GripFullSample)
            ||!FMath::IsFinite(GripReleaseStartSample)
            ||!FMath::IsFinite(GripReleaseEndSample)
            ||GripFullSample<0.0
            ||GripReleaseStartSample<GripFullSample
            ||GripReleaseEndSample<GripReleaseStartSample)
            GripFullSample=GripReleaseStartSample=GripReleaseEndSample=-1.0;
    }
    const auto& SO=J->GetArrayField(TEXT("source_offset_cm")); const auto& TO=J->GetArrayField(TEXT("target_offset_cm"));
    if(SO.Num()!=3||TO.Num()!=3)return Fail(TEXT("Invalid placement offsets"));
    SourceOffset=FVector(SO[0]->AsNumber(),SO[1]->AsNumber(),SO[2]->AsNumber());
    TargetOffset=FVector(TO[0]->AsNumber(),TO[1]->AsNumber(),TO[2]->AsNumber());
    const TArray<TSharedPtr<FJsonValue>>* TaskScale=nullptr;
    if(J->TryGetArrayField(TEXT("task_object_scale_from_source"),TaskScale)&&TaskScale&&TaskScale->Num()==3)
    {
        TaskObjectScaleFromSource=FVector((*TaskScale)[0]->AsNumber(),(*TaskScale)[1]->AsNumber(),(*TaskScale)[2]->AsNumber());
        if(!FMath::IsFinite(TaskObjectScaleFromSource.X)||!FMath::IsFinite(TaskObjectScaleFromSource.Y)||!FMath::IsFinite(TaskObjectScaleFromSource.Z)
            ||TaskObjectScaleFromSource.X<=0.0f||TaskObjectScaleFromSource.Y<=0.0f||TaskObjectScaleFromSource.Z<=0.0f)
            return Fail(TEXT("Invalid task object scale"));
    }
    double TargetObjectScale=1.0;
    if(J->TryGetNumberField(TEXT("object_scale"),TargetObjectScale))
    {
        if(!FMath::IsFinite(TargetObjectScale)||TargetObjectScale<=0.0)
            return Fail(TEXT("Invalid target object scale"));
    }
    TargetTaskObjectScaleFromSource=TaskObjectScaleFromSource
        *static_cast<float>(TargetObjectScale);

    const TSharedPtr<FJsonObject>* Skeletal=nullptr;
    if(!J->TryGetObjectField(TEXT("skeletal_replay"),Skeletal)||!Skeletal||!Skeletal->IsValid())return Fail(TEXT("Replay has no skeletal assets"));
    FString SourceMeshPath,TargetMeshPath,SourceAnimationPath,TargetAnimationPath;
    FString PelvisCalibrationMount, TargetPelvisMount;
    FVector SourceAlignment=FVector::ZeroVector;
    FVector TargetAlignment=FVector::ZeroVector;
    const TArray<TSharedPtr<FJsonValue>>* Alignment=nullptr;
    const bool bNamedTracks=(*Skeletal)->HasField(TEXT("source"))||(*Skeletal)->HasField(TEXT("target"));
    FString ReferenceTrack = TEXT("source");
    if ((*Skeletal)->HasField(TEXT("grasp_reference_track"))
        && (!(*Skeletal)->TryGetStringField(TEXT("grasp_reference_track"), ReferenceTrack)
            || (ReferenceTrack != TEXT("source") && ReferenceTrack != TEXT("target"))))
        return Fail(TEXT("grasp_reference_track must name a source or target track"));
    GraspReferenceTrack = ReferenceTrack == TEXT("target") ? 1 : 0;
    TrackIdentities[0] = TEXT("smplx");
    TrackIdentities[1] = TEXT("g1");
    if(bNamedTracks)
    {
        const TSharedPtr<FJsonObject>* Source=nullptr;
        const TSharedPtr<FJsonObject>* Target=nullptr;
        if(!(*Skeletal)->TryGetObjectField(TEXT("source"),Source)||!Source->IsValid()
            ||!(*Skeletal)->TryGetObjectField(TEXT("target"),Target)||!Target->IsValid()
            ||!(*Source)->TryGetStringField(TEXT("mesh"),SourceMeshPath)
            ||!(*Source)->TryGetStringField(TEXT("animation"),SourceAnimationPath)
            ||!(*Target)->TryGetStringField(TEXT("mesh"),TargetMeshPath)
            ||!(*Target)->TryGetStringField(TEXT("animation"),TargetAnimationPath))
            return Fail(TEXT("Skeletal replay needs a mesh and animation on each track"));
        for (int32 Side = 0; Side < 2; ++Side)
        {
            const FJsonObject& Slot = Side ? **Target : **Source;
            if (Slot.HasField(TEXT("embodiment")) && !Slot.TryGetStringField(TEXT("embodiment"), TrackIdentities[Side]))
                return Fail(TEXT("Replay track identity must be a string"));
            TrackIdentities[Side] = TrackIdentities[Side].TrimStartAndEnd().ToLower();
            if (TrackIdentities[Side].IsEmpty()) return Fail(TEXT("Empty replay track identity"));
            bool LegacyAdapter;
            if (Slot.HasField(TEXT("use_legacy_adapter")) && !Slot.TryGetBoolField(TEXT("use_legacy_adapter"), LegacyAdapter))
                return Fail(TEXT("Skeletal replay use_legacy_adapter must be a boolean"));
        }
        if (TrackIdentities[0] == TrackIdentities[1]) return Fail(TEXT("Replay tracks must have distinct identities"));
        if((*Source)->HasField(TEXT("alignment_cm"))
            &&(!(*Source)->TryGetArrayField(TEXT("alignment_cm"),Alignment)||Alignment->Num()!=3))
            return Fail(TEXT("Source skeletal alignment must contain three coordinates"));
        if((*Source)->HasField(TEXT("pelvis_calibration_mount"))
            &&(!(*Source)->TryGetStringField(TEXT("pelvis_calibration_mount"),PelvisCalibrationMount)
                ||PelvisCalibrationMount.IsEmpty()))
            return Fail(TEXT("Source pelvis calibration needs a named mount track"));
        if((*Target)->HasField(TEXT("pelvis_calibration_mount"))
            &&(!(*Target)->TryGetStringField(TEXT("pelvis_calibration_mount"),TargetPelvisMount)
                ||TargetPelvisMount.IsEmpty()))
            return Fail(TEXT("Target pelvis calibration needs a named mount track"));
        const TArray<TSharedPtr<FJsonValue>>* TargetValues=nullptr;
        if((*Target)->HasField(TEXT("alignment_cm")))
        {
            if(!(*Target)->TryGetArrayField(TEXT("alignment_cm"),TargetValues)||TargetValues->Num()!=3)
                return Fail(TEXT("Target skeletal alignment must contain three coordinates"));
            TargetAlignment=FVector((*TargetValues)[0]->AsNumber(),(*TargetValues)[1]->AsNumber(),(*TargetValues)[2]->AsNumber());
            if(TargetAlignment.ContainsNaN())return Fail(TEXT("Invalid target skeletal alignment"));
        }
    }
    else
    {
        // Compatibility decoding for existing two-body HiPHI caches.
        (*Skeletal)->TryGetStringField(TEXT("smplx_mesh"),SourceMeshPath);
        (*Skeletal)->TryGetStringField(TEXT("g1_mesh"),TargetMeshPath);
        (*Skeletal)->TryGetStringField(TEXT("smplx_animation"),SourceAnimationPath);
        (*Skeletal)->TryGetStringField(TEXT("g1_animation"),TargetAnimationPath);
        (*Skeletal)->TryGetArrayField(TEXT("smplx_alignment_cm"),Alignment);
        PelvisCalibrationMount=TEXT("smplx:third_person");
    }
    if(Alignment&&Alignment->Num()==3)
        SourceAlignment=FVector((*Alignment)[0]->AsNumber(),(*Alignment)[1]->AsNumber(),(*Alignment)[2]->AsNumber());
    if(SourceAlignment.ContainsNaN())return Fail(TEXT("Invalid source skeletal alignment"));
    USkeletalMesh* SourceAsset=LoadObject<USkeletalMesh>(nullptr,*SourceMeshPath); USkeletalMesh* TargetAsset=LoadObject<USkeletalMesh>(nullptr,*TargetMeshPath);
    SourceAnimation=LoadObject<UAnimSequence>(nullptr,*SourceAnimationPath); TargetAnimation=LoadObject<UAnimSequence>(nullptr,*TargetAnimationPath);
    if(!SourceAsset||!TargetAsset||!SourceAnimation||!TargetAnimation)return Fail(TEXT("Cannot load skeletal mesh/animation assets"));
    if(SourceAnimation->GetSkeleton()!=SourceAsset->GetSkeleton()||TargetAnimation->GetSkeleton()!=TargetAsset->GetSkeleton())return Fail(TEXT("Animation skeleton does not match mesh"));
    // Flat HiPHI packages encode this basis implicitly. In the named format
    // the basis travels with the clip, regardless of its source/target slot.
    FQuat SourceBasis = FRotator(0., 0., 90.).Quaternion(), TargetBasis = FQuat::Identity;
    if (bNamedTracks &&
        (!ReadTrackBasis(*(*Skeletal)->GetObjectField(TEXT("source")), *SourceAsset, SourceBasis) ||
         !ReadTrackBasis(*(*Skeletal)->GetObjectField(TEXT("target")), *TargetAsset, TargetBasis)))
        return Fail(TEXT("mesh_to_actor_xyzw must be a finite unit quaternion on each track"));
    SourceSkeletalMesh->SetRelativeRotation(SourceBasis);
    TargetSkeletalMesh->SetRelativeRotation(TargetBasis);
    SourceSkeletalMesh->SetSkinnedAssetAndUpdate(SourceAsset); TargetSkeletalMesh->SetSkinnedAssetAndUpdate(TargetAsset);
    CalibrateReplayHinges(SourceSkeletalMesh,SourceAnimation,0);
    CalibrateReplayHinges(TargetSkeletalMesh,TargetAnimation,1);
    SourceSamplerA->SetSkeletalMeshAsset(SourceAsset); SourceSamplerB->SetSkeletalMeshAsset(SourceAsset);
    TargetSamplerA->SetSkeletalMeshAsset(TargetAsset); TargetSamplerB->SetSkeletalMeshAsset(TargetAsset);
    SourceSkeletalMesh->SetRenderInMainPass(true);
    SourceSkeletalMesh->SetRenderInDepthPass(true);
    SourceSkeletalMesh->SetVisibleInSceneCaptureOnly(false);
    SourceSkeletalMesh->SetHiddenInSceneCapture(false);
    SourceSkeletalMesh->SetOwnerNoSee(false);
    SourceSkeletalMesh->SetOnlyOwnerSee(false);
    SourceSkeletalMesh->bComponentUseFixedSkelBounds=false;
    SourceSkeletalMesh->bIncludeComponentLocationIntoBounds=true;
    // These replay clips retain authored root translation inside the animation
    // instead of moving the component. The imported mesh bounds do not follow
    // that root far enough, so SceneCapture frustum-culls a valid visible mesh
    // while its shadow is still rendered. Cover the complete clip trajectory.
    SourceSkeletalMesh->SetBoundsScale(10.0f);
    TargetSkeletalMesh->SetBoundsScale(10.0f);
    SourceBaseRelativeLocation=SourceOffset+SourceAlignment;
    TargetBaseRelativeLocation=TargetOffset+TargetAlignment;
    SourceSkeletalMesh->SetRelativeLocation(SourceBaseRelativeLocation);
    TargetSkeletalMesh->SetRelativeLocation(TargetBaseRelativeLocation);
    for(USkeletalMeshComponent* Mesh:{SourceSamplerA,SourceSamplerB,TargetSamplerA,TargetSamplerB})
    {
        Mesh->SetAnimationMode(EAnimationMode::AnimationSingleNode); Mesh->SetPlayRate(0.0f); Mesh->SetEnableGravity(false);
        Mesh->VisibilityBasedAnimTickOption=EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
    }
    SourceSamplerA->PlayAnimation(SourceAnimation,false); SourceSamplerB->PlayAnimation(SourceAnimation,false);
    TargetSamplerA->PlayAnimation(TargetAnimation,false); TargetSamplerB->PlayAnimation(TargetAnimation,false);
    for(USkeletalMeshComponent* Mesh:{SourceSamplerA,SourceSamplerB,TargetSamplerA,TargetSamplerB})Mesh->SetPlayRate(0.0f);

    const auto& Meshes=J->GetArrayField(TEXT("target_meshes")); ManifestPartCount=Meshes.Num();
    TArray<int32> PropIndices;
    if (J->HasField(TEXT("object_part_indices")))
    {
        const TArray<TSharedPtr<FJsonValue>>* Indices = nullptr;
        if (!J->TryGetArrayField(TEXT("object_part_indices"), Indices))
            return Fail(TEXT("object_part_indices must be an array"));
        for (const auto& Value : *Indices)
        {
            if (!Value.IsValid() || Value->Type != EJson::Number)
                return Fail(TEXT("Object part index must be a number"));
            const double Index = Value->AsNumber();
            if (!FMath::IsFinite(Index) || Index<0 || Index>=Meshes.Num() || Index!=int32(Index)
                || PropIndices.Contains(int32(Index)))
                return Fail(TEXT("Object part indices must be distinct mesh indices"));
            PropIndices.Add(int32(Index));
        }
    }
    else
    {
        // In early paired packages the G1 geometry was unlabelled or marked "g1".
        for (int32 Index=0; Index<Meshes.Num(); ++Index)
        {
            const auto Part = Meshes[Index]->AsObject();
            if (!Part.IsValid()) return Fail(TEXT("Invalid target mesh"));
            FString LegacyPartRole;
            if (Part->TryGetStringField(TEXT("role"),LegacyPartRole) && !LegacyPartRole.Equals(TEXT("g1"),ESearchCase::IgnoreCase))
                PropIndices.Add(Index);
        }
    }
    ObjectHasBoxSurface.Reset();
    for (const int32 ManifestIndex : PropIndices)
    {
        const TSharedPtr<FJsonObject> M=Meshes[ManifestIndex]->AsObject(); if(!M.IsValid())return Fail(TEXT("Invalid target mesh"));
        FString PartRole=FString::Printf(TEXT("object_%d"),ManifestIndex); M->TryGetStringField(TEXT("role"),PartRole);
        TArray<FVector> V; TArray<int32> T;
        for(const auto& Point:M->GetArrayField(TEXT("vertices"))){const auto& A=Point->AsArray(); if(A.Num()!=3)return Fail(TEXT("Invalid object vertex")); V.Add(FVector(A[0]->AsNumber(),A[1]->AsNumber(),A[2]->AsNumber()));}
        for(const auto& Index:M->GetArrayField(TEXT("triangles")))T.Add(Index->AsNumber());
        if(!V.Num()||T.Num()%3)return Fail(TEXT("Invalid object triangles"));
        FBox LocalBounds(ForceInit); for(const FVector& Point:V)LocalBounds+=Point;
        // Only a closed box can be tested against its six bounding planes.
        // Open furniture and round props retain their own surface geometry.
        uint8 Faces=0;
        bool bBox=T.Num()>=36;
        for(int32 Face=0;Face+2<T.Num() && bBox;Face+=3)
        {
            bool bOnFace=false;
            for(int32 Axis=0;Axis<3;++Axis)
                for(int32 Side=0;Side<2;++Side)
                {
                    const double Plane=Side?LocalBounds.Max[Axis]:LocalBounds.Min[Axis];
                    bool bOnPlane=true;
                    for(int32 Corner=0;Corner<3;++Corner)
                        bOnPlane&=V.IsValidIndex(T[Face+Corner])
                            && FMath::Abs(V[T[Face+Corner]][Axis]-Plane)<0.01;
                    if(bOnPlane){Faces|=1<<(2*Axis+Side);bOnFace=true;}
                }
            bBox=bOnFace;
        }
        ObjectHasBoxSurface.Add(bBox && Faces==63 && LocalBounds.GetExtent().GetMin()>KINDA_SMALL_NUMBER);
        UProceduralMeshComponent* Part=NewObject<UProceduralMeshComponent>(this); Part->SetupAttachment(RootComponent); Part->RegisterComponent(); MakeMesh(Part,V,T);
        ObjectParts.Add(Part); ObjectRoles.Add(PartRole); ObjectTransformIndices.Add(ManifestIndex); ObjectLocalCenters.Add(LocalBounds.GetCenter()); ObjectLocalHalfExtents.Add(LocalBounds.GetExtent()); TaskObjectLatchStates.Add(FTaskObjectLatchState());
    }
    const FString Dir=FPaths::GetPath(Path);
    FString ObjectTransformsFile;
    if(!J->TryGetStringField(TEXT("object_transforms_file"),ObjectTransformsFile))
        ObjectTransformsFile=TEXT("g1_transforms.bin");
    if(ObjectTransformsFile.IsEmpty()||FPaths::GetCleanFilename(ObjectTransformsFile)!=ObjectTransformsFile)
        return Fail(TEXT("Object transform track must be a file in the replay package"));
    if(!ManifestPartCount||!FFileHelper::LoadFileToArray(TargetBytes,*(Dir/ObjectTransformsFile))
        ||TargetBytes.Num()!=int64(Frames)*ManifestPartCount*28)
        return Fail(TEXT("Target transform binary size mismatch"));
    const TArray<TSharedPtr<FJsonValue>>* MountValues=nullptr;
    if(J->TryGetArrayField(TEXT("camera_mounts"),MountValues))for(const auto& Value:*MountValues)CameraMountNames.Add(Value->AsString().ToLower());
    if(CameraMountNames.IsEmpty())return Fail(TEXT("Replay needs at least one camera mount track"));
    FString CameraMountFile;
    if(!J->TryGetStringField(TEXT("camera_mounts_file"),CameraMountFile)||CameraMountFile.IsEmpty())return Fail(TEXT("Replay has no authoritative camera mount file"));
    if(!FFileHelper::LoadFileToArray(CameraMountBytes,*(Dir/CameraMountFile))||CameraMountBytes.Num()!=int64(Frames)*CameraMountNames.Num()*28)return Fail(TEXT("Camera mount binary size mismatch"));
    while (CameraMounts.Num() < CameraMountNames.Num())
    {
        USceneComponent* Mount = NewObject<USceneComponent>(this);
        Mount->SetupAttachment(GetRootComponent());
        AddInstanceComponent(Mount);
        Mount->RegisterComponent();
        CameraMounts.Add(Mount);
    }

    SetReplayVisibility(true,true,false);
    for (int32 Side=0; Side<2; ++Side)
    {
        const FString& Mount=Side ? TargetPelvisMount : PelvisCalibrationMount;
        if (Mount.IsEmpty()) continue;
        const int32 PelvisMount=CameraMountNames.IndexOfByKey(Mount.ToLower());
        const FName Pelvis=HumanoidRig::ResolveBone(Side ? *TargetAsset : *SourceAsset,TEXT("pelvis"));
        if(PelvisMount==INDEX_NONE||Pelvis.IsNone())
            return Fail(TEXT("Pelvis calibration requires a matched bone and mount track"));
        const float* MountData=reinterpret_cast<const float*>(CameraMountBytes.GetData())+PelvisMount*7;
        const FVector DesiredPelvis(MountData[0],MountData[1],MountData[2]);
        if(DesiredPelvis.ContainsNaN())return Fail(TEXT("Invalid pelvis calibration position"));
        auto* Mesh=Side ? TargetSkeletalMesh : SourceSkeletalMesh;
        auto* Sampler=Side ? TargetSamplerA : SourceSamplerA;
        if (bNamedTracks && !(*Skeletal)->GetObjectField(Side ? TEXT("target") : TEXT("source"))->HasField(TEXT("mesh_to_actor_xyzw")))
            Mesh->SetRelativeRotation(MatchReferenceBasis(*Sampler,Pelvis,MountData,
                CameraMountNames.Num()*7,Frames,FramesPerSecond,Mesh->GetRelativeRotation().Quaternion()));
        Sampler->SetPosition(0.f,false); Sampler->TickAnimation(0.f,false); Sampler->RefreshBoneTransforms();
        const FVector ActualPelvis=Mesh->GetRelativeTransform().TransformPosition(
            Sampler->GetSocketTransform(Pelvis,RTS_Component).GetLocation());
        const FVector Offset=DesiredPelvis-ActualPelvis;
        if (!Side) SourceCalibrationOffset=Offset;
        Mesh->SetRelativeLocation(Mesh->GetRelativeLocation()+Offset);
    }
    // The pelvis calibration becomes the playback baseline. Ground placement
    // is a separate delta captured below; keeping the old baseline here would
    // add this calibration twice on every sampled frame.
    SourceBaseRelativeLocation=SourceSkeletalMesh->GetRelativeLocation();
    TargetBaseRelativeLocation=TargetSkeletalMesh->GetRelativeLocation();
    // Re-evaluate frame zero after changing the component transform so every
    // socket, camera mount, and status sample observes the calibrated pose.
    if(!BindReplayCameras() || !SetReplayFrame(0))return false;
    // LoadReplayFile samples frame zero before the replay owner is positioned
    // at its route start. The first real playback sample must capture the
    // initial prop pose in the final world placement, so discard any latch
    // initialized by those setup-only samples.
    for(FTaskObjectLatchState& Latch:TaskObjectLatchStates)Latch.Reset();
    bSourceGripContactStarted=false;
    SourceGripContactSample=-1.0;
    bReplayInitializationComplete=true;
    return true;
}

bool AG1ReplayActor::SetReplayVisibility(bool bShowSource,bool bShowTarget,bool bShowGround)
{
    SetVisible(SourceSkeletalMesh,bShowSource); SetVisible(TargetSkeletalMesh,bShowTarget);
    for(int32 I=0;I<ObjectParts.Num();++I){const bool bSource=ObjectRoles[I].Equals(TEXT("source_object"),ESearchCase::IgnoreCase); SetVisible(ObjectParts[I],bSource?bShowSource:bShowTarget);}
    SetVisible(Ground,bShowGround); return true;
}

bool AG1ReplayActor::UpdatePoseBlend(UPoseableMeshComponent* Output,
    USkeletalMeshComponent* SamplerA,USkeletalMeshComponent* SamplerB,
    UAnimSequence* Animation,const float FrameA,const float FrameB,const float BlendAlpha)
{
    const auto Evaluate=[this](USkeletalMeshComponent* Sampler,const float Frame)
    {
        Sampler->SetPosition(Frame/FramesPerSecond,false);
        Sampler->TickAnimation(0.0f,false);
        Sampler->RefreshBoneTransforms();
    };
    Evaluate(SamplerA,FrameA); Evaluate(SamplerB,FrameB);
    const TArray<FTransform> PoseA=SamplerA->GetBoneSpaceTransforms();
    const TArray<FTransform> PoseB=SamplerB->GetBoneSpaceTransforms();
    if(PoseA.Num()!=PoseB.Num()||PoseA.Num()!=Output->GetNumBones())return false;
    Output->BoneSpaceTransforms.SetNumUninitialized(PoseA.Num());
    for(int32 I=0;I<PoseA.Num();++I)
    {
        Output->BoneSpaceTransforms[I].Blend(PoseA[I],PoseB[I],BlendAlpha);
        Output->BoneSpaceTransforms[I].NormalizeRotation();
    }
    Output->MarkRefreshTransformDirty(); Output->RefreshBoneTransforms();
    return true;
}

bool AG1ReplayActor::ConfigureLowerBodyLocomotion(const FString& AnimationPath)
{
    return ConfigureGait(0, AnimationPath);
}

bool AG1ReplayActor::SetLowerBodyLocomotion(const float TimeSeconds,const float BlendAlpha)
{
    if(!FMath::IsFinite(TimeSeconds)||TimeSeconds<0.0f
        ||!FMath::IsFinite(BlendAlpha)||BlendAlpha<0.0f||BlendAlpha>1.0f)
        return Fail(TEXT("Invalid lower-body locomotion sample"));
    const bool bWasActive=SourceLocomotionBlendAlpha>KINDA_SMALL_NUMBER;
    const bool bNowActive=BlendAlpha>KINDA_SMALL_NUMBER;
    if(bNowActive&&!bWasActive)
    {
        // The replay endpoint and the reusable walk cycle generally have
        // unrelated phase zeroes.  Defer matching until SetReplayBlend has
        // evaluated this frame's authored pose, then choose a phase separately
        // for SMPL-X and G1.
        bPendingSourceLocomotionPhaseMatch=true;
        bPendingTargetLocomotionPhaseMatch=true;
        SourceLocomotionPhaseOffsetSeconds=0.0f;
        TargetLocomotionPhaseOffsetSeconds=0.0f;
    }
    else if(!bNowActive)
    {
        bPendingSourceLocomotionPhaseMatch=false;
        bPendingTargetLocomotionPhaseMatch=false;
    }
    SourceLocomotionTimeSeconds=TimeSeconds;
    SourceLocomotionBlendAlpha=BlendAlpha;
    return true;
}

bool AG1ReplayActor::ConfigureTargetLowerBodyLocomotion(const FString& AnimationPath)
{
    return ConfigureGait(1, AnimationPath);
}

bool AG1ReplayActor::ConfigureGait(int32 Track, const FString& AnimationPath)
{
    auto* Mesh = Track == 0 ? SourceSkeletalMesh : TargetSkeletalMesh;
    auto* Sampler = Track == 0 ? SourceLocomotionSampler : TargetLocomotionSampler;
    auto* Asset = Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    auto* Clip = LoadObject<UAnimSequence>(nullptr, *AnimationPath);
    if (!Asset || !Clip || Clip->GetSkeleton() != Asset->GetSkeleton())
        return Fail(FString::Printf(TEXT("Gait %s must match the replay skeleton"), *AnimationPath));
    TArray<FName> Legs, Feet;
    if (!BindGaitLegs(*Asset, Legs, Feet)) return Fail(TEXT("Gait requires two bound leg chains"));
    FReplayGaitCalibration Calibration;
    Calibration.ExpectedTravelYaw = GaitCalibration[Track].ExpectedTravelYaw;
    Calibration.FacingRelativeTravelYaw = GaitCalibration[Track].FacingRelativeTravelYaw;
    const FQuat Basis = Mesh->GetRelativeRotation().Quaternion();
    float TravelSpeed = 0.f;
    const bool bTravels = MeasureAnimationTravel(*Asset, *Clip, Basis, Calibration.ForwardYaw, TravelSpeed);
    const FVector Expected = Calibration.ExpectedTravelYaw.IsSet()
        ? Basis.RotateVector(FRotator(0., Calibration.ExpectedTravelYaw.GetValue(), 0.).Vector()).GetSafeNormal2D()
        : FRotator(0., Calibration.FacingRelativeTravelYaw.Get(0.), 0.).RotateVector(HumanoidRig::ResolveForward(*Asset, Basis));
    const bool bCheckHeading = Calibration.ExpectedTravelYaw.IsSet() || Calibration.FacingRelativeTravelYaw.IsSet();
    if ((!bTravels || bCheckHeading) && Expected.IsNearlyZero()) return Fail(TEXT("Cannot resolve gait heading"));
    if (bTravels && bCheckHeading
        && FMath::Abs(FMath::FindDeltaAngleDegrees(double(Calibration.ForwardYaw), Expected.Rotation().Yaw)) > 45.)
        return Fail(FString::Printf(TEXT("Gait travel %.1f differs from expected heading %.1f degrees"),
            Calibration.ForwardYaw, Expected.Rotation().Yaw));
    if (!bTravels) Calibration.ForwardYaw = Expected.Rotation().Yaw;
    if(UEgoLocomotionCatalog* Catalog=UEgoLocomotionCatalog::LoadDefault())
    {
        for(const FEgoGroundAction& Action:Catalog->GroundActions)
        {
            if(!Action.Database)continue;
            bool bContains=false;
            for(int32 I=0;I<Action.Database->GetNumAnimationAssets();++I)
                bContains|=Action.Database->GetAnimationAsset(I)==Clip;
            if(!bContains)continue;
            Calibration.ReferenceSpeed=Action.ReferenceSpeed;
            Calibration.MinPlayRate=Action.MinPlayRate;
            Calibration.MaxPlayRate=Action.MaxPlayRate;
            break;
        }
    }

    Sampler->SetSkeletalMeshAsset(Asset);
    Sampler->SetAnimationMode(EAnimationMode::AnimationSingleNode);
    Sampler->SetEnableGravity(false);
    Sampler->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
    Sampler->PlayAnimation(Clip, true);
    Sampler->SetPlayRate(0.f);
    if (bContinuousInteractionGrasp || Calibration.ReferenceSpeed <= 0.f)
    {
        const float Stride = MeasureSkeletalStrideSpeed(Sampler, Clip, Basis);
        if (Stride > 0.f) Calibration.ReferenceSpeed = Stride;
        else if (Calibration.ReferenceSpeed <= 0.f) Calibration.ReferenceSpeed = TravelSpeed;
    }
    if (Calibration.ReferenceSpeed <= 0.f) return Fail(TEXT("Gait has no calibrated authored speed"));
    GaitCalibration[Track] = Calibration;
    ReplayLegBones[Track] = MoveTemp(Legs);
    ReplayPhaseFeet[Track] = MoveTemp(Feet);
    (Track == 0 ? SourceLocomotionAnimation : TargetLocomotionAnimation) = Clip;
    (Track == 0 ? SourceLocomotionPhaseOffsetSeconds : TargetLocomotionPhaseOffsetSeconds) = 0.f;
    (Track == 0 ? SourceLocomotionPhaseMatchCost : TargetLocomotionPhaseMatchCost) = 0.;
    (Track == 0 ? bPendingSourceLocomotionPhaseMatch : bPendingTargetLocomotionPhaseMatch) = SourceLocomotionBlendAlpha > KINDA_SMALL_NUMBER;
    return true;
}

bool AG1ReplayActor::SampleSeamlessLowerBodyLocomotionPose(
    USkeletalMeshComponent* Sampler,UAnimSequence* Animation,
    const float TimeSeconds,TArray<FTransform>& OutPose)
{
    OutPose.Reset();
    if(!Sampler||!Animation)return false;
    const float Duration=Animation->GetPlayLength();
    if(Duration<=KINDA_SMALL_NUMBER)return false;
    // Imported walk clips often contain a valid cycle followed by a short
    // return-to-start tail.  Modulo over the full asset hard-cuts that tail to
    // frame zero and can move an ankle by almost a metre.  Use the tail and
    // the clip prefix as a fixed overlap instead: immediately before wrap the
    // raw pose reaches Duration-Window; immediately after wrap it starts from
    // the same pose and cross-fades continuously into the prefix.
    const float BlendWindow=FMath::Min(0.15f,Duration*0.2f);
    const float CycleDuration=Duration-BlendWindow;
    if(CycleDuration<=KINDA_SMALL_NUMBER)return false;
    const float PositiveTime=FMath::Max(0.0f,TimeSeconds);
    const float Phase=FMath::Fmod(PositiveTime,CycleDuration);
    auto Sample=[&](const float Position,TArray<FTransform>& Pose)
    {
        Sampler->SetPosition(FMath::Clamp(Position,0.0f,Duration),false);
        Sampler->TickAnimation(0.0f,false);
        Sampler->RefreshBoneTransforms();
        Pose=Sampler->GetBoneSpaceTransforms();
        return Pose.Num()==Sampler->GetNumBones();
    };
    if(Phase>=BlendWindow)
        return Sample(Phase,OutPose);
    TArray<FTransform> TailPose,PrefixPose;
    if(!Sample(Phase+CycleDuration,TailPose)
        ||!Sample(Phase,PrefixPose)
        ||TailPose.Num()!=PrefixPose.Num())return false;
    const float LinearAlpha=FMath::Clamp(Phase/BlendWindow,0.0f,1.0f);
    const float Alpha=LinearAlpha*LinearAlpha*(3.0f-2.0f*LinearAlpha);
    OutPose.SetNumUninitialized(TailPose.Num());
    for(int32 Index=0;Index<TailPose.Num();++Index)
    {
        OutPose[Index].Blend(TailPose[Index],PrefixPose[Index],Alpha);
        OutPose[Index].NormalizeRotation();
    }
    return true;
}

float AG1ReplayActor::FindBestLowerBodyLocomotionPhase(
    USkeletalMeshComponent* Sampler,UAnimSequence* Animation,
    UPoseableMeshComponent* CurrentMesh,const TArray<FName>& Bones,
    const TArray<FName>& Feet,double& OutCost)
{
    OutCost=0.0;
    if(!Sampler||!Animation||!CurrentMesh)return 0.0f;
    const float Duration=Animation->GetPlayLength();
    if(Duration<=KINDA_SMALL_NUMBER)return 0.0f;

    constexpr int32 PhaseSamples=48;
    const float SeamWindow=FMath::Min(0.15f,Duration*0.2f);
    const float CycleDuration=Duration-SeamWindow;
    const float SearchStart=(CycleDuration>2.0f*SeamWindow)
        ?SeamWindow:0.0f;
    const float SearchSpan=FMath::Max(
        CycleDuration-SearchStart,KINDA_SMALL_NUMBER);
    double BestCost=TNumericLimits<double>::Max();
    float BestTime=0.0f;
    for(int32 SampleIndex=0;SampleIndex<PhaseSamples;++SampleIndex)
    {
        // Match against raw interior poses.  The synthetic overlap is for
        // continuity at runtime and should not become the chosen support pose.
        const float Time=SearchStart+SearchSpan*static_cast<float>(SampleIndex)
            /static_cast<float>(PhaseSamples);
        Sampler->SetPosition(Time,false);
        Sampler->TickAnimation(0.0f,false);
        Sampler->RefreshBoneTransforms();
        const TArray<FTransform>& SampledPose=Sampler->GetBoneSpaceTransforms();
        double Cost=0.0;
        for(const FName Bone:Bones)
        {
            const int32 Index=CurrentMesh->GetBoneIndex(Bone);
            if(Index==INDEX_NONE||!SampledPose.IsValidIndex(Index))continue;
            const double Angle=CurrentMesh->BoneSpaceTransforms[Index]
                .GetRotation().AngularDistance(
                    SampledPose[Index].GetRotation());
            Cost+=Angle*Angle;
        }
        // Local joint angles choose the gross pose.  Relative ankle/foot
        // positions disambiguate mirrored gait phases and strongly prefer the
        // same support leg without depending on actor/world placement.
        for(const FName Foot:Feet)
        {
            if(CurrentMesh->GetBoneIndex(Foot)==INDEX_NONE
                ||Sampler->GetBoneIndex(Foot)==INDEX_NONE)continue;
            const FVector Delta=
                CurrentMesh->GetSocketTransform(Foot,RTS_Component).GetLocation()
                -Sampler->GetSocketTransform(Foot,RTS_Component).GetLocation();
            Cost+=Delta.SizeSquared()/400.0;
        }
        if(Cost<BestCost)
        {
            BestCost=Cost;
            BestTime=Time;
        }
    }
    OutCost=FMath::IsFinite(BestCost)?BestCost:0.0;
    return BestTime;
}

bool AG1ReplayActor::ApplyLowerBodyLocomotion(int32 Track)
{
    auto* Clip = Track == 0 ? SourceLocomotionAnimation : TargetLocomotionAnimation;
    if (!Clip || SourceLocomotionBlendAlpha <= KINDA_SMALL_NUMBER) return true;
    auto* Mesh = Track == 0 ? SourceSkeletalMesh : TargetSkeletalMesh;
    auto* Sampler = Track == 0 ? SourceLocomotionSampler : TargetLocomotionSampler;
    bool& Pending = Track == 0 ? bPendingSourceLocomotionPhaseMatch : bPendingTargetLocomotionPhaseMatch;
    float& Offset = Track == 0 ? SourceLocomotionPhaseOffsetSeconds : TargetLocomotionPhaseOffsetSeconds;
    if (Pending)
    {
        double& Cost = Track == 0 ? SourceLocomotionPhaseMatchCost : TargetLocomotionPhaseMatchCost;
        Offset = FindBestLowerBodyLocomotionPhase(Sampler, Clip, Mesh, ReplayLegBones[Track], ReplayPhaseFeet[Track], Cost);
        Pending = false;
    }
    TArray<FTransform> Pose;
    if (!SampleSeamlessLowerBodyLocomotionPose(Sampler, Clip, SourceLocomotionTimeSeconds + Offset, Pose) ||
        Pose.Num() != Mesh->GetNumBones()) return false;
    for (const FName Bone : ReplayLegBones[Track])
    {
        const int32 Index = Mesh->GetBoneIndex(Bone);
        if (!Pose.IsValidIndex(Index)) return false;
        FTransform& Base = Mesh->BoneSpaceTransforms[Index];
        Base.SetRotation(FQuat::Slerp(Base.GetRotation(), Pose[Index].GetRotation(), SourceLocomotionBlendAlpha).GetNormalized());
    }
    Mesh->MarkRefreshTransformDirty();
    Mesh->RefreshBoneTransforms();
    return true;
}

bool AG1ReplayActor::ApplyPickupFootPlant(int32 Track, double Sample)
{
    auto& Support = PickupSupport[Track];
    Support.bActive = false;
    Support.ErrorCm[0] = Support.ErrorCm[1] = 0.;
    auto* Mesh = Track == 0 ? SourceSkeletalMesh : TargetSkeletalMesh;
    if (!bPickupFootPlantEnabled || !bReplayInitializationComplete || !bHandDrivenObject
        || bContinuousInteractionGrasp || !Mesh->IsVisible() || GripFullSample < 0.) return true;

    if (!Support.bSampled)
    {
        // Infer contact from the demonstration on its own clock, before route
        // placement, lower-body blending, or corrections to the executing rig.
        auto* ReferenceMesh = GraspReferenceTrack == 0 ? SourceSkeletalMesh : TargetSkeletalMesh;
        const auto* Clip = GraspReferenceTrack == 0 ? SourceAnimation : TargetAnimation;
        const int32 End = FMath::Min(FMath::CeilToInt(GripFullSample),Frames-1);
        for (int32 Side=0; Side<2; ++Side)
        {
            const FName RefAnkle = ReplayLandmark(ReferenceMesh,HumanoidRig::SidedRole(Side==0,TEXT("ankle")));
            const FName RefKnee = ReplayLandmark(ReferenceMesh,HumanoidRig::SidedRole(Side==0,TEXT("knee")));
            if (RefAnkle.IsNone() || RefKnee.IsNone() || !Clip || !Clip->GetSkeleton()) continue;
            const auto& Skeleton = Clip->GetSkeleton()->GetReferenceSkeleton();
            if (Skeleton.FindBoneIndex(RefAnkle)==INDEX_NONE || Skeleton.FindBoneIndex(RefKnee)==INDEX_NONE) continue;
            const FVector Knee = NavigationFootLock::SampleSequenceBoneComponent(Clip,RefKnee,0.).GetLocation();
            TArray<FTransform> Foot;
            TArray<double> Height;
            double LowestAnkleHeight = TNumericLimits<double>::Max();
            for (int32 Frame=0; Frame<=End; ++Frame)
            {
                const double Time = FMath::Min(double(Frame),GripFullSample)/FramesPerSecond;
                Foot.Add(NavigationFootLock::SampleSequenceBoneComponent(Clip,RefAnkle,Time));
                Height.Add(ReferenceMesh->GetRelativeTransform().TransformPosition(Foot.Last().GetLocation()).Z);
                LowestAnkleHeight = FMath::Min(LowestAnkleHeight,Height.Last());
            }
            const double Shin = FVector::Distance(Knee,Foot[0].GetLocation());
            if (Shin <= KINDA_SMALL_NUMBER) continue;
            auto& Weights = Support.ContactWeights[Side];
            Weights.Init(0.f,Foot.Num());
            const int32 Ramp = FMath::Max(1,FMath::RoundToInt(.1*FramesPerSecond));
            int32 Begin = 0;
            for (int32 Frame=0; Frame<=End+1; ++Frame)
            {
                if (Frame<=End)
                {
                    const int32 A = FMath::Max(0,Frame-1), B = FMath::Min(End,Frame+1);
                    const double Dt = FMath::Max(1.,FMath::Min(double(B),GripFullSample)-A)/FramesPerSecond;
                    if (Height[Frame]-LowestAnkleHeight <= .12*Shin
                        && FVector::Distance(Foot[A].GetLocation(),Foot[B].GetLocation()) <= .35*Shin*Dt
                        && Foot[A].GetRotation().AngularDistance(Foot[B].GetRotation()) <= FMath::DegreesToRadians(50.)*Dt)
                        continue;
                }
                if (Frame-Begin >= Ramp || (Begin==0 && Frame==End+1))
                {
                    for (int32 I=Begin; I<Frame; ++I)
                    {
                        const double Enter = Begin==0 ? 1. : double(I-Begin+1)/Ramp;
                        const double Exit = Frame>End ? 1. : double(Frame-I)/Ramp;
                        const double T = FMath::Min3(Enter,Exit,1.);
                        Weights[I] = float(T*T*(3.-2.*T));
                    }
                }
                Begin = Frame+1;
            }
        }
        Support.bSampled = true;
    }
    // Starting another run or seeking cannot reuse a world-space anchor.
    if (Sample < Support.LastSample-KINDA_SMALL_NUMBER || Sample > Support.LastSample+1.5)
    {
        Support.bAnchored[0] = Support.bAnchored[1] = false;
        if (Sample <= GripFullSample) Support.bReleased = false;
    }
    Support.LastSample = Sample;
    const bool bHasGait = (Track==0 ? SourceLocomotionAnimation : TargetLocomotionAnimation) != nullptr;
    const double Blend = bHasGait ? FMath::Clamp(double(SourceLocomotionBlendAlpha),0.,1.)
                                  : (Sample > GripFullSample + KINDA_SMALL_NUMBER ? 1. : 0.);
    Support.ReleaseAlpha = Blend*Blend*(3.-2.*Blend);
    Support.bReleased |= Support.ReleaseAlpha >= 1.-KINDA_SMALL_NUMBER;
    for (int32 Side=0; Side<2; ++Side)
    {
        const auto& Weights = Support.ContactWeights[Side];
        double Weight = 0.;
        if (!Weights.IsEmpty() && !Support.bReleased)
        {
            const double Frame = FMath::Clamp(Sample,0.,double(Weights.Num()-1));
            const int32 A = FMath::FloorToInt(Frame);
            Weight = (1.-Support.ReleaseAlpha)*FMath::Lerp(Weights[A],Weights[FMath::CeilToInt(Frame)],Frame-A);
        }
        Support.bStationary[Side] = Weight > KINDA_SMALL_NUMBER;
        if (!Support.bStationary[Side])
        {
            Support.bAnchored[Side] = false;
            continue;
        }
        const FName Hip = ReplayLandmark(Mesh,HumanoidRig::SidedRole(Side==0,TEXT("hip")));
        const FName Knee = ReplayLandmark(Mesh,HumanoidRig::SidedRole(Side==0,TEXT("knee")));
        const FName Ankle = ReplayLandmark(Mesh,HumanoidRig::SidedRole(Side==0,TEXT("ankle")));
        const FTransform Current = Mesh->GetSocketTransform(Ankle,RTS_World);
        if (!Support.bAnchored[Side])
        {
            Support.AnchorWorld[Side] = Current;
            Support.bAnchored[Side] = true;
            Support.bCaptured = true;
        }
        FTransform Desired;
        Desired.Blend(Current,Support.AnchorWorld[Side],Weight);
        Desired.NormalizeRotation();
        if (!SolveLegToWorldAnchor(Mesh,Hip,Knee,Ankle,Desired)) return false;
        Support.ErrorCm[Side] = FVector::Distance(Desired.GetLocation(),Mesh->GetSocketLocation(Ankle));
        Support.bActive = true;
    }
    return true;
}

bool AG1ReplayActor::BindReplayCameras()
{
    CameraBindings.Reset(CameraMountNames.Num());
    for (int32 I = 0; I < CameraMountNames.Num(); ++I)
    {
        FReplayCameraBinding& Binding = CameraBindings.AddDefaulted_GetRef();
        FString TrackName;
        if (!CameraMountNames[I].Split(TEXT(":"), &TrackName, &Binding.View, ESearchCase::CaseSensitive, ESearchDir::FromEnd))
            continue;
        if (TrackName == TrackIdentities[0]) Binding.Side = 0;
        else if (TrackName == TrackIdentities[1]) Binding.Side = 1;
        // Older named packages kept the original channel labels on the binary.
        else if (TrackName == TEXT("smplx") || TrackName == TEXT("source")) Binding.Side = 0;
        else if (TrackName == TEXT("g1") || TrackName == TEXT("target")) Binding.Side = 1;
        else continue; // Independent calibration or world-space track.

        for (int32 Previous = 0; Previous < I; ++Previous)
            if (Binding.Side == CameraBindings[Previous].Side && Binding.View == CameraBindings[Previous].View)
                return Fail(TEXT("Duplicate camera view on a replay track"));

        auto* Mesh = Binding.Side ? TargetSkeletalMesh : SourceSkeletalMesh;
        if (Binding.View == TEXT("first_person"))
        {
            Binding.Bone = ReplayLandmark(Mesh, TEXT("camera_origin"));
            continue;
        }
        if (Binding.View != TEXT("third_person")) continue;
        auto* Sampler = Binding.Side ? TargetSamplerA : SourceSamplerA;
        Sampler->SetPosition(0.f, false);
        Sampler->TickAnimation(0.f, false);
        Sampler->RefreshBoneTransforms();
        const FTransform Packed = SamplePackedTransform(CameraMountBytes, Frames, CameraMountNames.Num(), I, 0.f);
        // Freeze the authored camera-to-bone transform before any runtime pose correction.
        Binding.Bone = ReplayLandmark(Mesh, TEXT("third_person_mount"));
        if (Binding.Bone.IsNone())
        {
            double Best = TNumericLimits<double>::Max();
            for (FName LandmarkRole : {FName(TEXT("pelvis")), FName(TEXT("spine2")), FName(TEXT("spine3"))})
            {
                const FName Bone = ReplayLandmark(Mesh, LandmarkRole);
                if (Bone.IsNone()) continue;
                const FTransform Anchor = Sampler->GetSocketTransform(Bone, RTS_Component) * Mesh->GetRelativeTransform();
                const double Distance = FVector::DistSquared(Anchor.GetLocation(), Packed.GetLocation());
                if (Distance < Best) { Best = Distance; Binding.Bone = Bone; }
            }
        }
        if (!Binding.Bone.IsNone())
        {
            Binding.AnchorAtBind = Sampler->GetSocketTransform(Binding.Bone, RTS_Component) * Mesh->GetRelativeTransform();
            Binding.BoneLocal = Packed.GetRelativeTransform(Binding.AnchorAtBind);
        }
    }
    return true;
}

void AG1ReplayActor::UpdateCameraMounts(const float FrameA,const float FrameB,const float BlendAlpha)
{
    for (int32 I = 0; I < CameraBindings.Num(); ++I)
    {
        const FReplayCameraBinding& Binding = CameraBindings[I];
        auto* Mount = CameraMounts[I];
        auto* Mesh = Binding.Side == INDEX_NONE ? nullptr : (Binding.Side ? TargetSkeletalMesh : SourceSkeletalMesh);
        if ((bGroundedObjectInteraction || bObjectRelativePose) && Binding.View == TEXT("third_person")
            && Mesh && !Binding.Bone.IsNone())
        {
            if (Mount->GetAttachParent() != Mesh || Mount->GetAttachSocketName() != Binding.Bone)
                Mount->AttachToComponent(Mesh, FAttachmentTransformRules::KeepRelativeTransform, Binding.Bone);
            Mount->SetRelativeTransform(Binding.BoneLocal);
            continue;
        }
        if (Mount->GetAttachParent() != GetRootComponent())
            Mount->AttachToComponent(GetRootComponent(), FAttachmentTransformRules::KeepRelativeTransform);
        const FTransform A = SamplePackedTransform(CameraMountBytes, Frames, CameraMountNames.Num(), I, FrameA);
        const FTransform B = SamplePackedTransform(CameraMountBytes, Frames, CameraMountNames.Num(), I, FrameB);
        FTransform Blended;
        Blended.Blend(A, B, BlendAlpha);
        Blended.NormalizeRotation();
        if (Mesh)
        {
            if (Binding.View == TEXT("first_person") && !Binding.Bone.IsNone())
                Blended.SetLocation(Mesh->GetSocketTransform(Binding.Bone, RTS_Actor).GetLocation());
            else
                Blended.AddToTranslation(Mesh->GetRelativeLocation() -
                    (Binding.Side ? TargetBaseRelativeLocation : SourceBaseRelativeLocation));
        }
        Mount->SetRelativeTransform(Blended);
    }
}

bool AG1ReplayActor::SetReplayFrame(int32 Index)
{
    return SetReplaySample(float(Index));
}

bool AG1ReplayActor::SetReplaySample(float Frame)
{
    return SetReplayBlend(Frame,Frame,0.0f);
}

bool AG1ReplayActor::SetTaskObjectOffset(const FVector Offset)
{
    if(!FMath::IsFinite(Offset.X)||!FMath::IsFinite(Offset.Y)||!FMath::IsFinite(Offset.Z))
        return Fail(TEXT("Invalid task object offset"));
    TaskObjectOffset=Offset; Error.Empty(); return true;
}

int32 AG1ReplayActor::ResolveReplayBodyOrTrack(const FString& BodyOrTrack) const
{
    const FString Name = BodyOrTrack.TrimStartAndEnd().ToLower();
    if (Name == TEXT("source")) return 0;
    if (Name == TEXT("target")) return 1;
    if (Name.IsEmpty()) return INDEX_NONE;
    if (Name == TrackIdentities[0]) return 0;
    if (Name == TrackIdentities[1]) return 1;
    return INDEX_NONE;
}

bool AG1ReplayActor::SetReplayMeshRootOffset(
    const FString& Embodiment,const FVector Offset)
{
    if(!FMath::IsFinite(Offset.X)||!FMath::IsFinite(Offset.Y)
        ||!FMath::IsFinite(Offset.Z))
        return Fail(TEXT("Replay mesh root offset is invalid"));
    const int32 Side = ResolveReplayBodyOrTrack(Embodiment);
    if (Side == INDEX_NONE) return Fail(TEXT("Unknown replay body or track for mesh root offset"));
    (Side == 0 ? SourceNavigationRootOffset : TargetNavigationRootOffset) = Offset;
    GripTracks[Side].bNavigationStanceAuthoritative = true;
    Error.Empty();
    return true;
}

bool AG1ReplayActor::RefreshHandSurfaceVertices(UPoseableMeshComponent* Mesh,const bool bFullSurface)
{
    if(!Mesh)return false;
    const USkeletalMesh* Asset=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    const FSkeletalMeshRenderData* RenderData=Mesh->GetSkeletalMeshRenderData();
    FSkinWeightVertexBuffer* SkinWeights=Mesh->GetSkinWeightBuffer(0);
    if(!Asset||!RenderData||RenderData->LODRenderData.IsEmpty()||!SkinWeights)
        return false;

    FHandSurfaceVertexCache& Cache=Mesh==SourceSkeletalMesh
        ?SourceHandSurfaceCache:TargetHandSurfaceCache;
    if(Cache.MeshAsset!=Asset||Cache.LeftVertexIndices.IsEmpty()
        ||Cache.RightVertexIndices.IsEmpty())
    {
        Cache=FHandSurfaceVertexCache();
        Cache.MeshAsset=Asset;
        const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
        TSet<int32> LeftBones,RightBones;
        TSet<int32> LeftThumbBones,RightThumbBones,LeftDigitBones,RightDigitBones;
        TArray<int32> DigitRoots;
        DigitRoots.Init(INDEX_NONE,Ref.GetNum());
        auto BindRegion = [&](bool bLeft, const TCHAR* Landmark, TSet<int32>& Region)
        {
            const FName Bone = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, Landmark));
            const int32 RootIndex = Ref.FindBoneIndex(Bone);
            if (RootIndex == INDEX_NONE) return;
            Region.Add(RootIndex);
            for (int32 Index = RootIndex + 1; Index < Ref.GetNum(); ++Index)
                if (Region.Contains(Ref.GetParentIndex(Index))) Region.Add(Index);
        };
        BindRegion(true, TEXT("wrist"), LeftBones);
        BindRegion(false, TEXT("wrist"), RightBones);
        if (LeftBones.IsEmpty() || RightBones.IsEmpty()) return false;
        for(const bool bLeft:{true,false})
            for(const TCHAR* Digit:{TEXT("thumb1"),TEXT("index1"),TEXT("middle1"),TEXT("ring1"),TEXT("pinky1")})
            {
                TSet<int32> Region;
                BindRegion(bLeft,Digit,Region);
                const int32 Root=Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset,HumanoidRig::SidedRole(bLeft,Digit)));
                for(const int32 Bone:Region)
                {
                    DigitRoots[Bone]=Root;
                    (bLeft?LeftDigitBones:RightDigitBones).Add(Bone);
                    if(FCString::Strcmp(Digit,TEXT("thumb1"))==0)
                        (bLeft?LeftThumbBones:RightThumbBones).Add(Bone);
                }
            }

        const FSkeletalMeshLODRenderData& LOD=RenderData->LODRenderData[0];
        const int32 MaxInfluences=SkinWeights->GetMaxBoneInfluences();
        TSet<FIntVector> BodyCells;
        const int32 LeftPalmBone=Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset,TEXT("left_palm")));
        const int32 RightPalmBone=Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset,TEXT("right_palm")));
        const int32 LeftWristBone=Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset,TEXT("left_wrist")));
        const int32 RightWristBone=Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset,TEXT("right_wrist")));
        for(const FSkelMeshRenderSection& Section:LOD.RenderSections)
        {
            for(uint32 LocalVertex=0;LocalVertex<Section.NumVertices;++LocalVertex)
            {
                const int32 VertexIndex=Section.BaseVertexIndex+LocalVertex;
                int32 LeftWeight=0,RightWeight=0,TotalWeight=0;
                int32 LeftPalmWeight=0,RightPalmWeight=0;
                int32 LeftThumbWeight=0,RightThumbWeight=0;
                int32 LeftDigitWeight=0,RightDigitWeight=0;
                int32 DominantRoot=INDEX_NONE,DominantDigitWeight=0;
                for(int32 Influence=0;Influence<MaxInfluences;++Influence)
                {
                    const int32 Weight=SkinWeights->GetBoneWeight(VertexIndex,Influence);
                    if(Weight<=0)continue;
                    const int32 BoneMapIndex=SkinWeights->GetBoneIndex(VertexIndex,Influence);
                    if(!Section.BoneMap.IsValidIndex(BoneMapIndex))continue;
                    const int32 BoneIndex=Section.BoneMap[BoneMapIndex];
                    TotalWeight+=Weight;
                    if(LeftBones.Contains(BoneIndex))LeftWeight+=Weight;
                    if(RightBones.Contains(BoneIndex))RightWeight+=Weight;
                    if(BoneIndex==LeftPalmBone||BoneIndex==LeftWristBone)LeftPalmWeight+=Weight;
                    if(BoneIndex==RightPalmBone||BoneIndex==RightWristBone)RightPalmWeight+=Weight;
                    if(LeftThumbBones.Contains(BoneIndex))LeftThumbWeight+=Weight;
                    if(RightThumbBones.Contains(BoneIndex))RightThumbWeight+=Weight;
                    if(LeftDigitBones.Contains(BoneIndex))LeftDigitWeight+=Weight;
                    if(RightDigitBones.Contains(BoneIndex))RightDigitWeight+=Weight;
                    if(DigitRoots[BoneIndex]!=INDEX_NONE&&Weight>DominantDigitWeight)
                    {
                        DominantRoot=DigitRoots[BoneIndex];
                        DominantDigitWeight=Weight;
                    }
                }
                if(TotalWeight<=0)continue;
                const int32 MinimumWeight=(TotalWeight+1)/2;
                if(LeftWeight<MinimumWeight && RightWeight<MinimumWeight)
                {
                    const FVector3f P=LOD.StaticVertexBuffers.PositionVertexBuffer.VertexPosition(VertexIndex);
                    const FIntVector Cell(FMath::FloorToInt(P.X),FMath::FloorToInt(P.Y),FMath::FloorToInt(P.Z));
                    if(!BodyCells.Contains(Cell))
                    {
                        BodyCells.Add(Cell);
                        Cache.BodySurfaceSamples.Add(VertexIndex);
                    }
                }
                if(LeftPalmWeight>=MinimumWeight && LeftDigitWeight*8<=TotalWeight)
                    Cache.LeftRigidPalmVertexIndices.Add(VertexIndex);
                if(RightPalmWeight>=MinimumWeight && RightDigitWeight*8<=TotalWeight)
                    Cache.RightRigidPalmVertexIndices.Add(VertexIndex);
                if(LeftThumbWeight>=MinimumWeight)Cache.LeftThumbVertexIndices.Add(VertexIndex);
                if(RightThumbWeight>=MinimumWeight)Cache.RightThumbVertexIndices.Add(VertexIndex);
                if(DominantRoot!=INDEX_NONE&&(LeftDigitWeight>=MinimumWeight||RightDigitWeight>=MinimumWeight))
                    Cache.DigitVertices[LeftDigitWeight>=MinimumWeight?0:1].FindOrAdd(DominantRoot).Add(VertexIndex);
                if(LeftWeight>=MinimumWeight)
                {
                    Cache.LeftVertexIndices.Add(VertexIndex);
                    Cache.LeftVertexSet.Add(VertexIndex);
                    Cache.HandVertexIndices.Add(VertexIndex);
                }
                if(RightWeight>=MinimumWeight)
                {
                    Cache.RightVertexIndices.Add(VertexIndex);
                    Cache.RightVertexSet.Add(VertexIndex);
                    Cache.HandVertexIndices.Add(VertexIndex);
                }
            }
        }
        if(Cache.LeftVertexIndices.IsEmpty()||Cache.RightVertexIndices.IsEmpty())
            return false;
    }

    const FSkeletalMeshLODRenderData& LOD=RenderData->LODRenderData[0];
    TArray<FMatrix44f> RefToLocals;
    Mesh->CacheRefToLocalMatrices(RefToLocals);
    const FPositionVertexBuffer& Positions=LOD.StaticVertexBuffers.PositionVertexBuffer;
    // Only hand vertices are read below. Re-zeroing the full SMPL-X vertex
    // buffer on every intermediate arm solve needlessly stalls the render/RPC
    // frame after dozens of carry samples. Preserve the allocated array and
    // overwrite each hand vertex that is actually queried this pass.
    if(Cache.SkinnedPositions.Num()!=static_cast<int32>(Positions.GetNumVertices()))
        Cache.SkinnedPositions.SetNumZeroed(Positions.GetNumVertices());
    const FHandContactState& LeftState=Mesh==SourceSkeletalMesh
        ?GripTracks[0].LeftHandState:GripTracks[1].LeftHandState;
    const FHandContactState& RightState=Mesh==SourceSkeletalMesh
        ?GripTracks[0].RightHandState:GripTracks[1].RightHandState;
    const int32 MaxInfluences=SkinWeights->GetMaxBoneInfluences();
    const auto SkinVertex=[&](const int32 VertexIndex)
    {
        if(!Cache.SkinnedPositions.IsValidIndex(VertexIndex))return;
        const FSkelMeshRenderSection* VertexSection=nullptr;
        for(const FSkelMeshRenderSection& Section:LOD.RenderSections)
        {
            const int32 SectionBegin=Section.BaseVertexIndex;
            const int32 SectionEnd=SectionBegin
                +static_cast<int32>(Section.NumVertices);
            if(VertexIndex>=SectionBegin&&VertexIndex<SectionEnd)
            {
                VertexSection=&Section;
                break;
            }
        }
        if(!VertexSection)return;
        const FVector3f Position=Positions.VertexPosition(VertexIndex);
        FVector3f Skinned=FVector3f::ZeroVector;
        int32 TotalWeight=0;
        for(int32 Influence=0;Influence<MaxInfluences;++Influence)
        {
            const int32 Weight=SkinWeights->GetBoneWeight(VertexIndex,Influence);
            const int32 BoneMapIndex=SkinWeights->GetBoneIndex(
                VertexIndex,Influence);
            if(Weight<=0||!VertexSection->BoneMap.IsValidIndex(BoneMapIndex))
                continue;
            const int32 BoneIndex=VertexSection->BoneMap[BoneMapIndex];
            if(!RefToLocals.IsValidIndex(BoneIndex))continue;
            Skinned+=RefToLocals[BoneIndex].TransformPosition(Position)
                *static_cast<float>(Weight);
            TotalWeight+=Weight;
        }
        if(TotalWeight>0)
            Cache.SkinnedPositions[VertexIndex]=Skinned
                /static_cast<float>(TotalWeight);
    };
    if(!bFullSurface&&LeftState.bHasSurfaceVertex&&RightState.bHasSurfaceVertex)
    {
        SkinVertex(LeftState.SurfaceVertexIndex);
        if(RightState.SurfaceVertexIndex!=LeftState.SurfaceVertexIndex)
            SkinVertex(RightState.SurfaceVertexIndex);
    }
    else
    {
        for(const int32 VertexIndex:Cache.HandVertexIndices)
        {
            const bool bNeedsLeft=!bFullSurface&&LeftState.bHasSurfaceVertex
                ?VertexIndex==LeftState.SurfaceVertexIndex
                :Cache.LeftVertexSet.Contains(VertexIndex);
            const bool bNeedsRight=!bFullSurface&&RightState.bHasSurfaceVertex
                ?VertexIndex==RightState.SurfaceVertexIndex
                :Cache.RightVertexSet.Contains(VertexIndex);
            if(bNeedsLeft||bNeedsRight)SkinVertex(VertexIndex);
        }
    }
    if(!bFullSurface)
    {
        for(const int32 Index:Cache.LeftPalmPatchIndices)SkinVertex(Index);
        for(const int32 Index:Cache.RightPalmPatchIndices)SkinVertex(Index);
    }
    return !Cache.SkinnedPositions.IsEmpty();
}

bool AG1ReplayActor::GetHandSurfaceVertexActorPosition(
    UPoseableMeshComponent* Mesh,const int32 VertexIndex,
    FVector& OutPositionActor)const
{
    if(!Mesh||VertexIndex<0)return false;
    const FHandSurfaceVertexCache& Cache=Mesh==SourceSkeletalMesh
        ?SourceHandSurfaceCache:TargetHandSurfaceCache;
    if(Cache.MeshAsset!=Mesh->GetSkinnedAsset()
        ||!Cache.SkinnedPositions.IsValidIndex(VertexIndex))return false;
    const FSkeletalMeshRenderData* Data=Mesh->GetSkeletalMeshRenderData();
    FSkinWeightVertexBuffer* Weights=Mesh->GetSkinWeightBuffer(0);
    if(!Data||Data->LODRenderData.IsEmpty()||!Weights)return false;
    const FVector PositionWorld=Mesh->GetComponentTransform().TransformPosition(
        FVector(USkinnedMeshComponent::GetSkinnedVertexPosition(
            Mesh,VertexIndex,Data->LODRenderData[0],*Weights)));
    OutPositionActor=GetActorTransform().InverseTransformPosition(PositionWorld);
    return true;
}

void AG1ReplayActor::CacheHandDrivenObjectWorldTransform(
    const int32 ObjectIndex,const FTransform& ObjectTransform,
    const bool bContactActive,const bool bAllowAcquisition)
{
    if(!TaskObjectLatchStates.IsValidIndex(ObjectIndex))return;
    FTaskObjectLatchState& Latch=TaskObjectLatchStates[ObjectIndex];
    if(!Latch.bInitialized)
    {
        Latch.InitialWorld=ObjectParts.IsValidIndex(ObjectIndex)
            ?ObjectParts[ObjectIndex]->GetComponentTransform()
            :FTransform::Identity;
        Latch.LastDrivenWorld=Latch.InitialWorld;
        Latch.bInitialized=true;
    }
    if(!bContactActive||(!Latch.bWasHandDriven&&!bAllowAcquisition))return;
    FTransform World=ObjectTransform;
    World.SetLocation(World.GetLocation()+TaskObjectOffset);
    const FTransform ActorWorld=GetActorTransform();
    World.SetLocation(ActorWorld.TransformPosition(World.GetLocation()));
    World.SetRotation(ActorWorld.GetRotation()*World.GetRotation());
    Latch.LastDrivenWorld=World;
    Latch.bWasHandDriven=true;
}

double AG1ReplayActor::GetInteractionHandAlpha(const bool bLeft)const
{
    if(InteractionContactWeights.IsEmpty())return 0.0;
    const double Sample=FMath::Clamp(InteractionSample,0.0,InteractionContactWeights.Num()-1.0);
    const int32 A=FMath::FloorToInt(Sample),B=FMath::Min(A+1,InteractionContactWeights.Num()-1);
    return FMath::Lerp(InteractionContactWeights[A][bLeft?0:1],
        InteractionContactWeights[B][bLeft?0:1],Sample-A);
}

double AG1ReplayActor::GetTemporalGripAlpha(
    const FTaskObjectLatchState& Latch,const double Sample,const bool bSettleBeforeLift)const
{
    if(bContinuousInteractionGrasp)
        return FMath::Max(GetInteractionHandAlpha(true),GetInteractionHandAlpha(false));
    if(Latch.AuthoredMotionStartSample<0.0)return 0.0;
    // Hands must already be on the replacement prop when the source prop first
    // leaves its support.  Starting this ramp at motion onset made the prop rise
    // for ~35 frames while the retargeted hands were still underneath it.
    const double FadeInEnd=Latch.AuthoredMotionStartSample;
    const double FadeInStart=FMath::Max(
        0.0,FadeInEnd-FMath::Max(1.0,0.5*FramesPerSecond));
    // The semantic place interval starts while the original prop is still
    // descending. Keep the grasp until that prop reaches its final support and
    // actually stops; fading from carry.end releases it dozens of frames early.
    const double FadeOutStart=Latch.AuthoredMotionStopSample>=FadeInEnd
        ?Latch.AuthoredMotionStopSample
        :(GripReleaseStartSample>=FadeInEnd
            ?GripReleaseStartSample
            :FMath::Max(FadeInEnd,Frames-1.0-0.25*FramesPerSecond));
    const double FadeOutEnd=FMath::Min(
        GripReleaseEndSample>=FadeOutStart
            ?GripReleaseEndSample:Frames-1.0,
        Frames-1.0);
    const auto SmoothStep=[](const double Value)
    {
        const double T=FMath::Clamp(Value,0.0,1.0);
        return T*T*(3.0-2.0*T);
    };
    if(Sample<FadeInStart)return 0.0;
    if(Sample<FadeInEnd)
    {
        // Leave a settling interval near contact while the prop is still
        // supported. The rate-limited elbows otherwise reach their grasp
        // targets only after lift and force the prop to chase the wrists.
        const double SettlingStart=FMath::Max(FadeInStart+1.0,
            FadeInEnd-0.18*FramesPerSecond);
        if(bSettleBeforeLift&&SettlingStart<FadeInEnd)
            return FMath::Min(0.989,
                0.98*SmoothStep((Sample-FadeInStart)/(SettlingStart-FadeInStart))
                +0.02*SmoothStep((Sample-SettlingStart)/(FadeInEnd-SettlingStart)));
        return SmoothStep((Sample-FadeInStart)
            /FMath::Max(FadeInEnd-FadeInStart,1e-6));
    }
    if(Sample<FadeOutStart)return 1.0;
    if(Sample<FadeOutEnd)
        return 1.0-SmoothStep((Sample-FadeOutStart)
            /FMath::Max(FadeOutEnd-FadeOutStart,1e-6));
    return 0.0;
}

double AG1ReplayActor::GetObjectHandOwnershipAlpha(
    const FTaskObjectLatchState& Latch,const double Sample)const
{
    // A supported prop must not become airborne to accommodate short arms.
    // Both rigs close their fixed material contacts through arm/torso IK.
    if(bGroundedObjectInteraction)return 0.0;
    // Grasp retention and placement trajectory authority are independent.
    // Guide the held prop to its task support throughout the place phase while
    // the hands remain constrained. Waiting for grip release gave a 45 cm
    // endpoint teleport because the clip has only 0--2 release samples.
    if(!bContinuousInteractionGrasp&&GripReleaseStartSample>=0.0
        &&Latch.AuthoredMotionStopSample>GripFullSample)
    {
        // Some source clips mark grip release on the frame the prop settles.
        // Finish giving the support authority before that frame, while
        // preserving the authored hand contact envelope.
        const double End=Latch.AuthoredMotionStopSample;
        const double Start=FMath::Max(GripFullSample,
            FMath::Min(GripReleaseStartSample,End-0.4*FramesPerSecond));
        const double T=FMath::Clamp((Sample-Start)/(End-Start),0.0,1.0);
        return Latch.HandOwnershipAlpha*(1.0-T*T*T*(10.0+T*(-15.0+6.0*T)));
    }
    if(GripReleaseStartSample<0.0
        ||Latch.AuthoredMotionStopSample<=GripReleaseStartSample)
        return Latch.HandOwnershipAlpha;
    const double T=FMath::Clamp((Sample-GripReleaseStartSample)
        /(Latch.AuthoredMotionStopSample-GripReleaseStartSample),0.0,1.0);
    return Latch.HandOwnershipAlpha*(1.0-T*T*(3.0-2.0*T));
}

double AG1ReplayActor::CarriedBodyWeight(const FTaskObjectLatchState& Latch,double Sample) const
{
    if(!bHandDrivenObject||bGroundedObjectInteraction||bContinuousInteractionGrasp
        ||!Latch.CarryOffsetFromBody.IsSet())return 0.0;
    const double Enter=Latch.DisplayedCarryAnchor.IsSet()?1.0
        :FMath::SmoothStep(0.,0.22*FramesPerSecond,double(Latch.CarryFramesWithBody));
    return Enter*Latch.TemporalGripAlpha*
        FMath::SmoothStep(0.08,0.85,GetObjectHandOwnershipAlpha(Latch,Sample));
}

bool AG1ReplayActor::FollowCarryingBody(UPoseableMeshComponent* Mesh,int32 PartIndex,
    double Sample,FTransform& Object,bool bCapture)
{
    auto& Latch=TaskObjectLatchStates[PartIndex];
    if(!bHandDrivenObject||bGroundedObjectInteraction||bContinuousInteractionGrasp)return false;
    const double CarryStart=GripFullSample>=0.0?GripFullSample:
        Latch.AuthoredMotionStartSample+0.75*FramesPerSecond;
    if(!Latch.CarryOffsetFromBody.IsSet()&&(!bCapture||Sample<CarryStart||Latch.TemporalGripAlpha<0.99))
        return false;
    FVector Body;
    if(!ReadCarryingBody(Mesh,Body))return false;
    if(bCapture)
    {
        Latch.CarryGuideActor=Object.GetLocation();
        Latch.CarryGuideRotation=Object.GetRotation();
        if(!Latch.CarryOffsetFromBody.IsSet())
        {
            if(Latch.DisplayedCarryAnchor.IsSet())
            {
                const FTransform& Anchor=Latch.DisplayedCarryAnchor.GetValue();
                Latch.CarryOffsetFromBody=Anchor.GetLocation();
                Latch.CarryRotationFromBody=Anchor.GetRotation();
                // The inherited pose already includes the previous clearance correction.
                Latch.PreviousCarryCorrectionWorld=FVector::ZeroVector;
                Latch.PreviousCarryCorrectionStep=FVector::ZeroVector;
            }
            else
            {
                Latch.CarryOffsetFromBody=Latch.CarryGuideActor+TaskObjectOffset-Body;
                Latch.CarryRotationFromBody=Latch.CarryGuideRotation;
            }
        }
        ++Latch.CarryFramesWithBody;
    }
    const double Weight=CarriedBodyWeight(Latch,Sample);
    if(Weight<=KINDA_SMALL_NUMBER)return false;
    const FVector Preferred=FMath::Lerp(Latch.CarryGuideActor,
        Body+Latch.CarryOffsetFromBody.GetValue()-TaskObjectOffset,Weight);
    const FTransform ActorWorld=GetActorTransform();
    Latch.CarryNominalWorld=ActorWorld.TransformPosition(Preferred+TaskObjectOffset);
    // Warm-start the clearance correction in the body-led frame. The
    // actual body motion is already in Preferred and needs no filter.
    Object.SetLocation(Preferred+ActorWorld.InverseTransformVector(
        Latch.PreviousCarryCorrectionWorld)*Weight);
    Object.SetRotation(FQuat::Slerp(Latch.CarryGuideRotation,Latch.CarryRotationFromBody,Weight).GetNormalized());
    return true;
}

bool AG1ReplayActor::UpdateGraspReference(float FrameA,float FrameB,float BlendAlpha)
{
    bHasSourceGraspReference=false;
    if(!bHandDrivenObject||bContinuousInteractionGrasp)return true;
    auto* ReferenceMesh = GraspReferenceTrack == 0 ? SourceSkeletalMesh : TargetSkeletalMesh;
    const int32 ReferenceObject = ObjectRoles.IndexOfByKey(GraspReferenceTrack == 0
        ? TEXT("source_object") : TEXT("target_object"));
    if(!ObjectTransformIndices.IsValidIndex(ReferenceObject))return false;
    const FQuat A=SamplePackedTransform(TargetBytes,Frames,ManifestPartCount,
        ObjectTransformIndices[ReferenceObject],FrameA).GetRotation();
    const FQuat B=SamplePackedTransform(TargetBytes,Frames,ManifestPartCount,
        ObjectTransformIndices[ReferenceObject],FrameB).GetRotation();
    const FQuat ObjectRotation=FQuat::Slerp(A,B,BlendAlpha).GetNormalized();
    for(int32 Side=0;Side<2;++Side)
    {
        const bool bLeft=Side==0;
        FQuat SourcePalm;
        const FReplayArmLandmarks Reference(ReferenceMesh,bLeft);
        if(!SemanticPalmFrame(ReferenceMesh,bLeft,SourcePalm)
            ||Reference.Wrist.IsNone()||Reference.Elbow.IsNone())return false;
        const FVector ReferenceForearm=(ReferenceMesh->GetSocketLocation(Reference.Wrist)
            -ReferenceMesh->GetSocketLocation(Reference.Elbow)).GetSafeNormal();
        const FVector ForearmInPalm=SourcePalm.UnrotateVector(
            GetActorTransform().InverseTransformVectorNoScale(ReferenceForearm));
        for(int32 Track=0;Track<2;++Track)
        {
            auto* Mesh=Track==0?SourceSkeletalMesh:TargetSkeletalMesh;
            const FReplayArmLandmarks Arm(Mesh,bLeft);
            FQuat Palm;
            if(Arm.Wrist.IsNone()||!SemanticPalmFrame(Mesh,bLeft,Palm))return false;
            const FQuat Wrist=Mesh->GetSocketTransform(Arm.Wrist,RTS_Actor).GetRotation();
            const FQuat PalmInWrist=(Wrist.Inverse()*Palm).GetNormalized();
            FReplayGripTrack& Grip=GripTracks[Track];
            Grip.SemanticInObject[Side]=(ObjectRotation.Inverse()*SourcePalm).GetNormalized();
            Grip.WristInObject[Side]=(Grip.SemanticInObject[Side]*PalmInWrist.Inverse()).GetNormalized();
            Grip.ForearmInWrist[Side]=PalmInWrist.RotateVector(ForearmInPalm);
            auto& Hand=bLeft?Grip.LeftHandState:Grip.RightHandState;
            if(Hand.bHasWristRotationInObject)
            {
                Hand.WristRotationInObject=Grip.WristInObject[Side];
                Hand.SourceSemanticGripInObject=Grip.SemanticInObject[Side];
                Hand.bHasSourceSemanticGrip=true;
            }
        }
    }
    bHasSourceGraspReference=true;
    return true;
}

FVector AG1ReplayActor::ProjectHeldObjectToReach(UPoseableMeshComponent* Mesh,
    const FTransform& ObjectTransform,const bool bUseCurrentFrameLimits)const
{
    const bool bSource=Mesh==SourceSkeletalMesh;
    const int32 Track=bSource?0:1;
    const FHandContactState& LeftState=bSource?GripTracks[0].LeftHandState:GripTracks[1].LeftHandState;
    const FHandContactState& RightState=bSource?GripTracks[0].RightHandState:GripTracks[1].RightHandState;
    const FQuat FittedRotation=ObjectTransform.GetRotation();
    FVector FittedLocation=ObjectTransform.GetLocation();
    if(!bUseCurrentFrameLimits&&bContinuousInteractionGrasp&&!bInteractionFirstFrame
        &&bInteractionPreviousObjectValid[Track])
    {
        // Among reachable placements prefer the previous feasible grasp.
        // A nearest fit to each new hand midpoint alone can jump between the
        // disconnected parts of two near-straight arm workspaces.
        FVector PreviousLocation=InteractionPreviousObjectPosition[Track];
        const FName PelvisName=ReplayLandmark(Mesh,TEXT("pelvis"));
        const int32 PelvisIndex=Mesh->GetBoneIndex(PelvisName);
        const auto& PreviousPose=InteractionPreviousFinalComponentPose[Track];
        if(PreviousPose.IsValidIndex(PelvisIndex))
        {
            // Preserve the previous feasible placement relative to the body,
            // rather than leaving it behind as the authored pelvis moves/turns.
            const FTransform PreviousPelvis=PreviousPose[PelvisIndex]*Mesh->GetRelativeTransform();
            const FTransform CurrentPelvis=Mesh->GetSocketTransform(PelvisName,RTS_Actor);
            PreviousLocation=CurrentPelvis.TransformPosition(PreviousPelvis.InverseTransformPosition(
                PreviousLocation+TaskObjectOffset))-TaskObjectOffset;
        }
        FittedLocation=FMath::Lerp(PreviousLocation,FittedLocation,0.15);
    }
    const FVector PreferredLocation=FittedLocation;
    // A midpoint fit alone need not be reachable by both short robot arms.
    // Project the held prop into their shared reach workspace before IK.
    // The material anchors and wrist/object rotations stay rigid; only the
    // freely carried prop translates. The caller retains pickup/placement
    // authority through its ownership blend.
    struct FGripReach
    {
        FVector Center;
        double Minimum;
        double Maximum;
        FVector PreviousDirection=FVector::ZeroVector;
    };
    TArray<FGripReach> ReachConstraints;
    const auto AddReach=[&](const FHandContactState& State,const FName Shoulder,
        const FName Elbow,const FName Wrist,const FReplayHingeLimit& Limit)
    {
        if(!State.bHasObjectAnchor
            ||!State.bHasWristRotationInObject||!State.bHasWristToContactLocal)return;
        const FVector S=Mesh->GetSocketTransform(Shoulder,RTS_Actor).GetLocation();
        const FVector E=Mesh->GetSocketTransform(Elbow,RTS_Actor).GetLocation();
        const FVector W=Mesh->GetSocketTransform(Wrist,RTS_Actor).GetLocation();
        const double Upper=(E-S).Size(),Lower=(W-E).Size();
        const double BendStep=bContinuousInteractionGrasp?5.0:10.0;
        const double BendFloor=FMath::Clamp(bContinuousInteractionGrasp?2.0:8.0,
            Limit.MinimumDegrees,Limit.MaximumDegrees);
        // A hand's previous elbow angle limits its speed, but the object can
        // stay in place while the elbow catches up. Using a thin bend shell
        // to place a shared prop can move it across the body between samples.
        const bool bPredictBend=bContinuousInteractionGrasp&&State.bHasBend;
        const double MinBend=FMath::Clamp(bUseCurrentFrameLimits?State.FrameMinimumBendDegrees
                :(bPredictBend?State.BendDegrees-BendStep:BendFloor),BendFloor,Limit.MaximumDegrees);
        const double MaxBend=FMath::Clamp(bUseCurrentFrameLimits?State.FrameMaximumBendDegrees
                :(bPredictBend?State.BendDegrees+BendStep:Limit.MaximumDegrees),MinBend,Limit.MaximumDegrees);
        const auto Reach=[&](const double Bend)
        {
            return FMath::Sqrt(FMath::Max(0.0,Upper*Upper+Lower*Lower
                +2.0*Upper*Lower*FMath::Cos(FMath::DegreesToRadians(Bend))));
        };
        FVector PalmOffset=(FittedRotation*State.WristRotationInObject).RotateVector(State.WristToContactLocal);
        if(bContinuousInteractionGrasp)
        {
            FVector Contact;
            if(!State.bHasSurfaceVertex||!GetHandSurfaceVertexActorPosition(Mesh,State.SurfaceVertexIndex,Contact))return;
            PalmOffset=Contact-W;
            if(bContinuousInteractionGrasp)
            {
                const FTransform WristActor=Mesh->GetSocketTransform(Wrist,RTS_Actor);
                const auto& Base=InteractionAuthoredComponentPose[Track];
                const int32 WristIndex=Mesh->GetBoneIndex(Wrist);
                if(Base.IsValidIndex(WristIndex))
                    PalmOffset=(Mesh->GetRelativeTransform().GetRotation()*Base[WristIndex].GetRotation())
                        .RotateVector(WristActor.GetRotation().UnrotateVector(PalmOffset));
            }
        }
        const FVector WristOffset=FittedRotation.RotateVector(State.ObjectAnchorLocal)+TaskObjectOffset-PalmOffset;
        FGripReach Constraint{S-WristOffset,Reach(MaxBend)+0.01,Reach(MinBend)-0.01};
        if(bContinuousInteractionGrasp&&!bInteractionFirstFrame)
        {
            const auto& Previous=InteractionPreviousFinalComponentPose[Track];
            const int32 ShoulderIndex=Mesh->GetBoneIndex(Shoulder),WristIndex=Mesh->GetBoneIndex(Wrist);
            if(Previous.IsValidIndex(ShoulderIndex)&&Previous.IsValidIndex(WristIndex))
                Constraint.PreviousDirection=Mesh->GetRelativeTransform().GetRotation().RotateVector(
                    Previous[WristIndex].GetLocation()-Previous[ShoulderIndex].GetLocation()).GetSafeNormal();
        }
        ReachConstraints.Add(Constraint);
    };
    for (const bool bLeft : {true,false})
    {
        const FReplayArmLandmarks Arm(Mesh,bLeft);
        if (!Arm.Base.IsNone() && !Arm.Elbow.IsNone() && !Arm.Wrist.IsNone())
            AddReach(bLeft ? LeftState : RightState,Arm.Base,Arm.Elbow,Arm.Wrist,
                GripTracks[Track].HingeLimits[bLeft?0:1]);
    }
    const int32 PartIndex=ObjectRoles.IndexOfByKey(bSource?TEXT("source_object"):TEXT("target_object"));
    if(bUseCurrentFrameLimits&&!bContinuousInteractionGrasp&&ReachConstraints.Num()==2
        &&TaskObjectLatchStates.IsValidIndex(PartIndex)
        &&InteractionSample<=TaskObjectLatchStates[PartIndex].AuthoredMotionStartSample+0.2*FramesPerSecond)
    {
        // At lift-off both elbows can be nearly straight, so sequential
        // projections into their thin reach shells can travel around the
        // intersection even when a nearby solution exists. Check the closest
        // point on each active boundary and on the boundary intersections.
        FVector Closest=PreferredLocation;
        double ClosestDistance=TNumericLimits<double>::Max();
        const auto Consider=[&](const FVector& Candidate)
        {
            for(const FGripReach& Reach:ReachConstraints)
            {
                const double Radius=FVector::Distance(Candidate,Reach.Center);
                if(Radius<Reach.Minimum-1.e-5||Radius>Reach.Maximum+1.e-5)return;
            }
            const double Distance=FVector::DistSquared(Candidate,PreferredLocation);
            if(Distance<ClosestDistance){Closest=Candidate; ClosestDistance=Distance;}
        };
        Consider(PreferredLocation);
        if(ClosestDistance==0.0)return Closest;
        for(const FGripReach& Reach:ReachConstraints)
        {
            const FVector Direction=(PreferredLocation-Reach.Center).GetSafeNormal();
            if(Direction.IsNearlyZero()) continue;
            Consider(Reach.Center+Direction*Reach.Minimum);
            Consider(Reach.Center+Direction*Reach.Maximum);
        }
        const FGripReach& A=ReachConstraints[0];
        const FGripReach& B=ReachConstraints[1];
        const FVector AxisDelta=B.Center-A.Center;
        const double Distance=AxisDelta.Size();
        if(Distance>1.e-6)
        {
            const FVector Axis=AxisDelta/Distance;
            const FVector PreferredOffset=PreferredLocation-A.Center;
            FVector Radial=(PreferredOffset-Axis*FVector::DotProduct(PreferredOffset,Axis)).GetSafeNormal();
            if(Radial.IsNearlyZero())
            {
                FVector Unused;
                Axis.FindBestAxisVectors(Radial,Unused);
            }
            for(const double RadiusA:{A.Minimum,A.Maximum})
                for(const double RadiusB:{B.Minimum,B.Maximum})
                {
                    const double Along=(RadiusA*RadiusA-RadiusB*RadiusB+Distance*Distance)/(2.0*Distance);
                    const double RadiusSquared=RadiusA*RadiusA-Along*Along;
                    if(RadiusSquared<0.0)continue;
                    Consider(A.Center+Axis*Along+Radial*FMath::Sqrt(RadiusSquared));
                }
        }
        if(ClosestDistance<TNumericLimits<double>::Max())return Closest;
    }
    for(int32 Iteration=0;Iteration<16;++Iteration)
    {
        const FVector Before=FittedLocation;
        for(const FGripReach& Reach:ReachConstraints)
        {
            const FVector Delta=FittedLocation-Reach.Center;
            const double Distance=Delta.Size();
            if(Distance>KINDA_SMALL_NUMBER)
                FittedLocation=Reach.Center+Delta*(FMath::Clamp(Distance,
                    Reach.Minimum,Reach.Maximum)/Distance);
        }
        if((FittedLocation-Before).SizeSquared()<1e-8)break;
    }
    // Alternating projections can stall between the INNER boundaries of two
    // arm-reach shells during initial acquisition. Both arms may be perfectly
    // able to grasp, but neither individual projection finds their intersection.
    // Solve the two-sphere intersection explicitly only when that happens.
    if(ReachConstraints.Num()==2)
    {
        const auto Satisfied=[&](const FGripReach& R)
        {
            const double D=FVector::Distance(FittedLocation,R.Center);
            return D>=R.Minimum-1.e-4&&D<=R.Maximum+1.e-4;
        };
        const FGripReach& A=ReachConstraints[0];
        const FGripReach& B=ReachConstraints[1];
        const FVector AxisVector=B.Center-A.Center;
        const double Distance=AxisVector.Size();
        if((!Satisfied(A)||!Satisfied(B))&&Distance>1.e-6)
        {
            const double Lower=FMath::Max3(A.Minimum,B.Minimum-Distance,Distance-B.Maximum);
            const double Upper=FMath::Min(A.Maximum,Distance+B.Maximum);
            if(Lower<=Upper)
            {
                const FVector Preferred=bContinuousInteractionGrasp?PreferredLocation:ObjectTransform.GetLocation();
                const double RadiusA=FMath::Clamp(FVector::Distance(Preferred,A.Center),Lower,Upper);
                const double LowerB=FMath::Max(B.Minimum,FMath::Abs(Distance-RadiusA));
                const double UpperB=FMath::Min(B.Maximum,Distance+RadiusA);
                if(LowerB<=UpperB)
                {
                    const double RadiusB=FMath::Clamp(FVector::Distance(Preferred,B.Center),LowerB,UpperB);
                    const FVector Axis=AxisVector/Distance;
                    const double Along=(RadiusA*RadiusA-RadiusB*RadiusB+Distance*Distance)/(2.0*Distance);
                    const FVector Centre=A.Center+Axis*Along;
                    FVector Radial=Preferred-Centre;
                    Radial-=Axis*FVector::DotProduct(Radial,Axis);
                    if(Radial.IsNearlyZero())
                    {
                        Radial=FittedRotation.RotateVector(FVector::UpVector);
                        Radial-=Axis*FVector::DotProduct(Radial,Axis);
                        if(Radial.IsNearlyZero())Radial=FVector::CrossProduct(Axis,FVector::RightVector);
                    }
                    FittedLocation=Centre+Radial.GetSafeNormal()*FMath::Sqrt(FMath::Max(0.0,RadiusA*RadiusA-Along*Along));
                }
            }
        }
    }
    if(bContinuousInteractionGrasp&&!bInteractionFirstFrame)
    {
        // A bend-speed limit only constrains the radius of a reachable wrist.
        // The common prop can still move around that shell by 17 degrees in a
        // frame. Project its position into both arms' continuous direction
        // cones as well; never clip joint rotations after closing the grasp.
        for(int32 Iteration=0;Iteration<96;++Iteration)
        {
            const FVector Before=FittedLocation;
            for(const FGripReach& Reach:ReachConstraints)
            {
                FVector Delta=FittedLocation-Reach.Center;
                const double Distance=Delta.Size();
                if(Distance<=KINDA_SMALL_NUMBER)continue;
                FVector Direction=Delta/Distance;
                if(!Reach.PreviousDirection.IsNearlyZero())
                {
                    const FQuat Turn=FQuat::FindBetweenNormals(Reach.PreviousDirection,Direction);
                    const double Angle=Turn.GetAngle(),Limit=FMath::DegreesToRadians(5.0);
                    if(Angle>Limit)Direction=FQuat::Slerp(FQuat::Identity,Turn,Limit/Angle)
                        .RotateVector(Reach.PreviousDirection).GetSafeNormal();
                }
                FittedLocation=Reach.Center+Direction*FMath::Clamp(Distance,Reach.Minimum,Reach.Maximum);
            }
            if((FittedLocation-Before).SizeSquared()<1.e-10)break;
        }
    }
    return FittedLocation;
}

bool AG1ReplayActor::RefitHandDrivenObjectFromHands(
    UPoseableMeshComponent* Mesh,FHandContactState& LeftState,
    FHandContactState& RightState,const FVector& ObjectLocalCenter,
    const FVector& ObjectLocalHalfExtent,
    const FVector& LeftWristToContact,const FVector& RightWristToContact,
    const double LeftAlpha,const double RightAlpha,double& FollowAlpha,
    double& FitErrorCm,double& LeftErrorCm,double& RightErrorCm,
    FVector& LeftErrorActor,FVector& RightErrorActor,
    FTransform& ObjectTransform)
{
    if(!Mesh)
    {
        FollowAlpha=0.0;
        return true;
    }
    const double LeftConfidence=LeftState.bHasObjectAnchor
        ?FMath::Clamp(LeftAlpha,0.0,1.0):0.0;
    const double RightConfidence=RightState.bHasObjectAnchor
        ?FMath::Clamp(RightAlpha,0.0,1.0):0.0;
    FollowAlpha=FMath::Max(LeftConfidence,RightConfidence);
    if(FollowAlpha<=KINDA_SMALL_NUMBER)return true;

    const FName LeftWrist=ReplayLandmark(Mesh,TEXT("left_wrist"));
    const FName RightWrist=ReplayLandmark(Mesh,TEXT("right_wrist"));
    if ((LeftConfidence>0.0 && LeftWrist.IsNone()) || (RightConfidence>0.0 && RightWrist.IsNone())) return false;
    FVector LeftContact=Mesh->GetSocketTransform(
        LeftWrist,RTS_Actor).GetLocation()+LeftWristToContact;
    FVector RightContact=Mesh->GetSocketTransform(
        RightWrist,RTS_Actor).GetLocation()+RightWristToContact;
    // Fit and IK must use the same rigid grasp frame. For G1 the wrist is
    // subsequently constrained to its captured object-relative orientation;
    // fitting the prop to a differently rotated authored palm first creates
    // an avoidable reach residual and a visible shift during hand-over.
    if(!bContinuousInteractionGrasp)
    {
        const auto RigidContact=[&](const FName Wrist,const FHandContactState& State,
            const FVector& Fallback)
        {
            if(!State.bHasWristRotationInObject||!State.bHasWristToContactLocal)
                return Fallback;
            return Mesh->GetSocketTransform(Wrist,RTS_Actor).GetLocation()
                +(ObjectTransform.GetRotation()*State.WristRotationInObject)
                    .RotateVector(State.WristToContactLocal);
        };
        LeftContact=RigidContact(LeftWrist,LeftState,LeftContact);
        RightContact=RigidContact(RightWrist,RightState,RightContact);
    }
    // Distance to the old prop pose is an acquisition test only. Once a hand
    // owns a fixed object-local anchor, testing it against the previous frame's
    // prop position creates a broken feedback loop: a downward hand movement
    // first exceeds the gate, then the prop remains behind forever. The
    // temporal grip phase controls retention and release after acquisition.
    const double LeftWeight=HandContactPoseWeight(LeftConfidence);
    const double RightWeight=HandContactPoseWeight(RightConfidence);
    if(LeftWeight<=KINDA_SMALL_NUMBER&&RightWeight<=KINDA_SMALL_NUMBER)
    {
        FitErrorCm=0.0;
        return true;
    }

    // ObjectAnchorLocal was mapped onto the replacement geometry when the grip
    // was acquired. It is a material point of the rigid object and must remain
    // fixed for the whole grasp. Reprojecting it from the current hand every
    // frame lets the anchor slide down the box, exactly cancelling the hand's
    // vertical motion and leaving the prop suspended in front of the actor.

    // Keep the authored prop rotation. Retargeted wrist frames do not reliably
    // preserve twist around the hand/object contact (the v34 SMPL-X trace lost
    // 562.8 degrees of authored object rotation after hand-drive acquisition).
    // The object translation below is still fitted to the live hand anchors,
    // while the original animation remains authoritative for prop orientation.
    const FQuat FittedRotation=ObjectTransform.GetRotation();
    FVector FittedLocation=FVector::ZeroVector;
    double TotalWeight=0.0;
    if(LeftWeight>KINDA_SMALL_NUMBER)
    {
        FittedLocation+=LeftWeight*(LeftContact
            -FittedRotation.RotateVector(LeftState.ObjectAnchorLocal)
            -TaskObjectOffset);
        TotalWeight+=LeftWeight;
    }
    if(RightWeight>KINDA_SMALL_NUMBER)
    {
        FittedLocation+=RightWeight*(RightContact
            -FittedRotation.RotateVector(RightState.ObjectAnchorLocal)
            -TaskObjectOffset);
        TotalWeight+=RightWeight;
    }
    if(TotalWeight<=KINDA_SMALL_NUMBER)return true;
    FittedLocation/=TotalWeight;
    FittedLocation=ProjectHeldObjectToReach(Mesh,FTransform(FittedRotation,FittedLocation),false);
    ObjectTransform.SetRotation(FittedRotation);
    ObjectTransform.SetLocation(FittedLocation);

    const FVector LeftPredicted=ObjectTransform.TransformPosition(
        LeftState.ObjectAnchorLocal)+TaskObjectOffset;
    const FVector RightPredicted=ObjectTransform.TransformPosition(
        RightState.ObjectAnchorLocal)+TaskObjectOffset;
    LeftErrorActor=LeftPredicted-LeftContact;
    RightErrorActor=RightPredicted-RightContact;
    if(LeftWeight>KINDA_SMALL_NUMBER)LeftErrorCm=LeftErrorActor.Size();
    if(RightWeight>KINDA_SMALL_NUMBER)RightErrorCm=RightErrorActor.Size();
    double ResidualSquared=0.0;
    double ResidualWeight=0.0;
    if(LeftWeight>KINDA_SMALL_NUMBER)
    {
        ResidualSquared+=LeftWeight*LeftErrorActor.SizeSquared();
        ResidualWeight+=LeftWeight;
    }
    if(RightWeight>KINDA_SMALL_NUMBER)
    {
        ResidualSquared+=RightWeight*RightErrorActor.SizeSquared();
        ResidualWeight+=RightWeight;
    }
    FitErrorCm=ResidualWeight>KINDA_SMALL_NUMBER
        ?FMath::Sqrt(ResidualSquared/ResidualWeight):0.0;
    return true;
}

bool AG1ReplayActor::FindHandSurfaceContactPoint(
    UPoseableMeshComponent* Mesh,const bool bLeft,
    const FTransform& ObjectTransform,const FVector& ObjectLocalCenter,
    const FVector& ObjectLocalHalfExtent,const FHandContactState* HandState,
    FVector& OutContactActor,int32& OutVertexIndex)const
{
    OutVertexIndex=INDEX_NONE;
    if(!Mesh)return false;
    const FHandSurfaceVertexCache& Cache=Mesh==SourceSkeletalMesh
        ?SourceHandSurfaceCache:TargetHandSurfaceCache;
    if(Cache.MeshAsset!=Mesh->GetSkinnedAsset()||Cache.SkinnedPositions.IsEmpty())
        return false;
    const TArray<int32>& Indices=bLeft
        ?Cache.LeftVertexIndices:Cache.RightVertexIndices;
    if(Indices.IsEmpty())return false;

    if(HandState&&HandState->bHasSurfaceVertex
        &&Indices.Contains(HandState->SurfaceVertexIndex)
        &&GetHandSurfaceVertexActorPosition(Mesh,HandState->SurfaceVertexIndex,
            OutContactActor))
    {
        OutVertexIndex=HandState->SurfaceVertexIndex;
        return true;
    }

    FVector BoneCenter;
    if (!HandContactCenter(Mesh,bLeft,BoneCenter)) return false;

    FVector NativeSurfaceActor=FVector::ZeroVector;
    if(bNativeGeometryContact)
    {
        const int32 Part=ObjectRoles.IndexOfByKey(Mesh==SourceSkeletalMesh
            ?TEXT("source_object"):TEXT("target_object"));
        FVector Surface;
        if(!ObjectParts.IsValidIndex(Part)||!ClosestPropSurface(ObjectParts[Part],
            ObjectTransform.InverseTransformPosition(BoneCenter),Surface))return false;
        NativeSurfaceActor=ObjectTransform.TransformPosition(Surface);
    }

    const FVector& ScaleFromSource=Mesh==TargetSkeletalMesh
        ?TargetTaskObjectScaleFromSource:TaskObjectScaleFromSource;
    const FVector SourceHalfExtent(
        ObjectLocalHalfExtent.X/FMath::Max(ScaleFromSource.X,1e-4f),
        ObjectLocalHalfExtent.Y/FMath::Max(ScaleFromSource.Y,1e-4f),
        ObjectLocalHalfExtent.Z/FMath::Max(ScaleFromSource.Z,1e-4f));
    const FVector BoneRelative=ObjectTransform.InverseTransformPosition(BoneCenter)
        -ObjectLocalCenter;
    const FVector FaceRatios(
        FMath::Abs(BoneRelative.X)/FMath::Max(SourceHalfExtent.X,1e-3),
        FMath::Abs(BoneRelative.Y)/FMath::Max(SourceHalfExtent.Y,1e-3),
        FMath::Abs(BoneRelative.Z)/FMath::Max(SourceHalfExtent.Z,1e-3));
    int32 FaceAxis=0;
    if(FaceRatios.Y>FaceRatios.X)FaceAxis=1;
    if(FaceRatios.Z>FaceRatios[FaceAxis])FaceAxis=2;
    double FaceSign=BoneRelative[FaceAxis]<0.0?-1.0:1.0;
    if(HandState&&HandState->bHasFace)
    {
        FaceAxis=HandState->FaceAxis;
        FaceSign=HandState->FaceSign;
    }
    const double FacePlane=FaceSign*SourceHalfExtent[FaceAxis];
    const FTransform ComponentToActor=Mesh->GetComponentTransform()
        .GetRelativeTransform(GetActorTransform());
    double BestScore=TNumericLimits<double>::Max();
    for(const int32 Index:Indices)
    {
        if(!Cache.SkinnedPositions.IsValidIndex(Index))continue;
        const FVector VertexActor=ComponentToActor.TransformPosition(
            FVector(Cache.SkinnedPositions[Index]));
        const FVector VertexLocal=ObjectTransform.InverseTransformPosition(VertexActor)
            -ObjectLocalCenter;
        const double NormalError=FMath::Abs(VertexLocal[FaceAxis]-FacePlane);
        double TangentialOutsideSquared=0.0;
        double BoneDistanceSquared=0.0;
        for(int32 Axis=0;Axis<3;++Axis)if(Axis!=FaceAxis)
        {
            const double Outside=FMath::Max(
                FMath::Abs(VertexLocal[Axis])-SourceHalfExtent[Axis],0.0);
            TangentialOutsideSquared+=Outside*Outside;
        }
        const double BoneDeltaSquared=(VertexActor-BoneCenter).SizeSquared();
        const double Score=bNativeGeometryContact
            ?FVector::Distance(VertexActor,NativeSurfaceActor)+0.25*FMath::Sqrt(BoneDeltaSquared)
            :NormalError
            +2.0*FMath::Sqrt(TangentialOutsideSquared)
            // Keep the selected surface point on the actual palm/fingers. The
            // previous score ignored distance along the face normal and only
            // weakly penalized tangential distance, so a G1 forearm/wrist vertex
            // could win over the palm merely because it was nearer the box plane.
            +0.75*FMath::Sqrt(BoneDeltaSquared);
        if(Score<BestScore)
        {
            BestScore=Score;
            OutVertexIndex=Index;
            OutContactActor=VertexActor;
        }
    }
    return OutVertexIndex!=INDEX_NONE;
}

bool AG1ReplayActor::ShouldAdaptTaskHands() const
{
    // Preview placement and retargeted prop scale already belong to the clip.
    return !bPreserveTaskAuthoredPose && (bHandDrivenObject
        || !TaskObjectOffset.IsNearlyZero(1.e-4f)
        || !TaskObjectScaleFromSource.Equals(FVector::OneVector,1.e-4f));
}

bool AG1ReplayActor::ApplyTaskObjectHandIK(UPoseableMeshComponent* Mesh,
    const FTransform& ObjectTransform,const FVector& ObjectLocalCenter,
    const FVector& ObjectLocalHalfExtent,const bool bLeft,double& OutContactErrorCm,double& OutContactAlpha,
    FVector& OutContactErrorActor,FVector& OutDesiredContactActor,
    FVector& OutWristToContactActor,const FVector* DesiredContactOverride,
    const FVector* WristToContactOverride,double ContactAlphaOverride,
    bool bAllowTangentialSlide,bool bCaptureOnly,FVector* OutObjectAnchorLocal,
    const double AuthoredGripAcquireDistanceCm,
    const double MaximumElbowBendStepDegreesOverride,
    const FQuat* WristRotationActorOverride)
{
    OutContactErrorCm=0.0;
    OutContactAlpha=0.0;
    OutContactErrorActor=FVector::ZeroVector;
    OutDesiredContactActor=FVector::ZeroVector;
    if(OutObjectAnchorLocal)*OutObjectAnchorLocal=FVector::ZeroVector;
    if(!WristToContactOverride)OutWristToContactActor=FVector::ZeroVector;
    if(bPreserveTaskAuthoredPose)
    {
        OutWristToContactActor=FVector::ZeroVector;
        return true;
    }
    // An unobserved hand must neither constrain the prop nor trigger repeated
    // nearest-surface searches (notably the free hand in one-handed lug).
    if(bContinuousInteractionGrasp&&GetInteractionHandAlpha(bLeft)<=KINDA_SMALL_NUMBER)
    {
        OutWristToContactActor=FVector::ZeroVector;
        return true;
    }
    if(!Mesh)return false;
    if(bContinuousInteractionGrasp&&!Mesh->IsVisible())
    {OutWristToContactActor=FVector::ZeroVector;return true;}
    if(!bHandDrivenObject&&!bCaptureOnly&&TaskObjectOffset.IsNearlyZero(1e-4f)
        &&TaskObjectScaleFromSource.Equals(FVector::OneVector,1e-4f))return true;
    const FReplayArmLandmarks Arm(Mesh,bLeft);
    const FName Shoulder=bHandDrivenObject&&!bGroundedObjectInteraction?Arm.Shoulder:Arm.Base;
    const FName Elbow=Arm.Elbow, Wrist=Arm.Wrist;
    const int32 ShoulderIndex=Mesh->GetBoneIndex(Shoulder);
    const int32 ElbowIndex=Mesh->GetBoneIndex(Elbow);
    const int32 WristIndex=Mesh->GetBoneIndex(Wrist);
    USkeletalMesh* Asset=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    if(!Asset||ShoulderIndex==INDEX_NONE||ElbowIndex==INDEX_NONE||WristIndex==INDEX_NONE)
        return false;
    const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
    int32 UpperAncestor=Ref.GetParentIndex(ElbowIndex);
    while(UpperAncestor!=INDEX_NONE&&UpperAncestor!=ShoulderIndex)
        UpperAncestor=Ref.GetParentIndex(UpperAncestor);
    int32 LowerAncestor=Ref.GetParentIndex(WristIndex);
    while(LowerAncestor!=INDEX_NONE&&LowerAncestor!=ElbowIndex)
        LowerAncestor=Ref.GetParentIndex(LowerAncestor);
    if(UpperAncestor!=ShoulderIndex||LowerAncestor!=ElbowIndex)
        return false;

    FTransform ShoulderCS=Mesh->GetSocketTransform(Shoulder,RTS_Component);
    FTransform ElbowCS=Mesh->GetSocketTransform(Elbow,RTS_Component);
    FTransform WristCS=Mesh->GetSocketTransform(Wrist,RTS_Component);
    const auto& AuthoredPose=InteractionAuthoredComponentPose[Mesh==SourceSkeletalMesh?0:1];
    const FTransform AuthoredShoulderCS=bContinuousInteractionGrasp&&AuthoredPose.IsValidIndex(ShoulderIndex)?AuthoredPose[ShoulderIndex]:ShoulderCS;
    const FTransform AuthoredElbowCS=bContinuousInteractionGrasp&&AuthoredPose.IsValidIndex(ElbowIndex)?AuthoredPose[ElbowIndex]:ElbowCS;
    const FTransform AuthoredWristCS=bContinuousInteractionGrasp&&AuthoredPose.IsValidIndex(WristIndex)?AuthoredPose[WristIndex]:WristCS;
    FHandContactState* HandState=nullptr;
    if(Mesh==SourceSkeletalMesh)
        HandState=bLeft?&GripTracks[0].LeftHandState:&GripTracks[0].RightHandState;
    else if(Mesh==TargetSkeletalMesh)
        HandState=bLeft?&GripTracks[1].LeftHandState:&GripTracks[1].RightHandState;
    // ObjectTransform is the authored actor-local transform. The visible prop
    // also includes the route/task offset, which may vary from pickup to place.
    // Use one effective transform for surface search, anchor capture, and IK so
    // the offset is neither ignored nor applied twice.
    FTransform EffectiveObjectTransform=ObjectTransform;
    EffectiveObjectTransform.SetLocation(
        EffectiveObjectTransform.GetLocation()+TaskObjectOffset);
    int32 ContactSurfaceVertexIndex=INDEX_NONE;
    const auto ContactPointActor=[this,Mesh,bLeft,Wrist,HandState,
        &ContactSurfaceVertexIndex,EffectiveObjectTransform,ObjectLocalCenter,
        ObjectLocalHalfExtent]()
    {
        FVector SurfacePointActor;
        if(bHandDrivenObject)
        {
            // After acquisition the palm contact is a fixed wrist-local grasp
            // point. Re-running a nearest-surface search over every SMPL-X hand
            // vertex several times per replay frame is both redundant and
            // prohibitively expensive. Rotate the captured local vector with
            // the authored wrist instead; surface search remains the one-time
            // acquisition path below.
            if(HandState&&HandState->bHasObjectAnchor
                &&HandState->bHasWristToContactLocal)
            {
                if(HandState->bHasSurfaceVertex&&GetHandSurfaceVertexActorPosition(
                    Mesh,HandState->SurfaceVertexIndex,SurfacePointActor))
                    return SurfacePointActor;
                const FTransform WristActor=
                    Mesh->GetSocketTransform(Wrist,RTS_Actor);
                return WristActor.GetLocation()
                    +WristActor.GetRotation().RotateVector(
                        HandState->WristToContactLocal);
            }
            if(FindHandSurfaceContactPoint(Mesh,bLeft,EffectiveObjectTransform,
                    ObjectLocalCenter,ObjectLocalHalfExtent,HandState,
                    SurfacePointActor,ContactSurfaceVertexIndex))
                return SurfacePointActor;
            return FVector(NAN,NAN,NAN);
        }
        FVector Center;
        return HandContactCenter(Mesh,bLeft,Center) ? Center : FVector(NAN,NAN,NAN);
    };
    const FTransform WristActorTransform=Mesh->GetSocketTransform(Wrist,RTS_Actor);
    const FVector WristActor=WristActorTransform.GetLocation();
    const FVector ContactActor=ContactPointActor();
    if(ContactActor.ContainsNaN())return false;
    // The palm offset is part of the grasp, not a quantity to re-estimate every
    // frame. Store it once in wrist-local coordinates, then rotate that fixed
    // vector with the untouched authored wrist pose. This removes a second
    // hand/object feedback path while preserving authored wrist articulation.
    FVector WristToContactActor=WristToContactOverride
        ?*WristToContactOverride
        :(!bContinuousInteractionGrasp&&HandState&&HandState->bHasWristToContactLocal
            ?WristActorTransform.GetRotation().RotateVector(
                HandState->WristToContactLocal)
            :ContactActor-WristActor);
    OutWristToContactActor=WristToContactActor;
    if(bContinuousInteractionGrasp)
    {
        const FQuat Preserved=(Mesh->GetRelativeTransform().GetRotation()*AuthoredWristCS.GetRotation()).GetNormalized();
        WristToContactActor=Preserved.RotateVector(WristActorTransform.GetRotation().UnrotateVector(ContactActor-WristActor));
        OutWristToContactActor=WristToContactActor;
    }
    const FVector ContactLocal=
        EffectiveObjectTransform.InverseTransformPosition(ContactActor);
    const FVector Relative=ContactLocal-ObjectLocalCenter;
    const FVector& GeometryScaleFromSource=Mesh==TargetSkeletalMesh
        ?TargetTaskObjectScaleFromSource:TaskObjectScaleFromSource;
    const FVector SourceHalfExtent(
        ObjectLocalHalfExtent.X/GeometryScaleFromSource.X,
        ObjectLocalHalfExtent.Y/GeometryScaleFromSource.Y,
        ObjectLocalHalfExtent.Z/GeometryScaleFromSource.Z);
    const FVector Outside(
        FMath::Max(FMath::Abs(Relative.X)-SourceHalfExtent.X,0.0f),
        FMath::Max(FMath::Abs(Relative.Y)-SourceHalfExtent.Y,0.0f),
        FMath::Max(FMath::Abs(Relative.Z)-SourceHalfExtent.Z,0.0f));
    const bool bInsideBounds=Outside.IsNearlyZero(1e-4f);
    double SignedSurfaceDistance=bInsideBounds
        ?-FMath::Min3(
            SourceHalfExtent.X-FMath::Abs(Relative.X),
            SourceHalfExtent.Y-FMath::Abs(Relative.Y),
            SourceHalfExtent.Z-FMath::Abs(Relative.Z))
        :Outside.Size();
    if(bNativeGeometryContact)
    {
        const int32 Part=ObjectRoles.IndexOfByKey(Mesh==SourceSkeletalMesh
            ?TEXT("source_object"):TEXT("target_object"));
        FVector Surface;
        if(!ObjectParts.IsValidIndex(Part)||!ClosestPropSurface(ObjectParts[Part],ContactLocal,Surface))return false;
        // Open scans do not define a signed volume. A chair's bounding box
        // interior cannot be treated as physical hand contact.
        SignedSurfaceDistance=FVector::Distance(ContactLocal,Surface);
    }
    if(Mesh==SourceSkeletalMesh)
    {
        (bLeft?GripTracks[0].LeftHandSurfaceDistanceCm:GripTracks[0].RightHandSurfaceDistanceCm)
            =SignedSurfaceDistance;
    }
    else if(Mesh==TargetSkeletalMesh)
    {
        (bLeft?GripTracks[1].LeftHandSurfaceDistanceCm:GripTracks[1].RightHandSurfaceDistanceCm)
            =SignedSurfaceDistance;
    }
    const FHandContactState* OtherHandState=nullptr;
    if(Mesh==SourceSkeletalMesh)
        OtherHandState=bLeft?&GripTracks[0].RightHandState:&GripTracks[0].LeftHandState;
    else if(Mesh==TargetSkeletalMesh)
        OtherHandState=bLeft?&GripTracks[1].RightHandState:&GripTracks[1].LeftHandState;
    constexpr double NumericalTouchToleranceCm=0.05;
    constexpr double GraspRetentionDistanceCm=8.0;
    const bool bGraspAlreadyAcquired=HandState&&HandState->bHasObjectAnchor;
    // A second hand must make its own surface contact before joining an
    // existing grasp.  A reach-distance join lets a nearby, non-contacting
    // hand perturb the bilateral fit; if it then leaves the retention band,
    // the object snaps back to the first hand's single-hand solution.
    const bool bOtherHandCanJoin=bHandDrivenObject&&OtherHandState
        &&OtherHandState->bHasObjectAnchor
        &&SignedSurfaceDistance<=NumericalTouchToleranceCm;
    // Authored prop motion tells us when the source animation has begun its
    // grasp/lift. Retargeted hands can remain a few centimetres off the
    // replacement prop even when their semantic grip is correct, so capture a
    // hand anchor inside a bounded envelope only during the capture-only pass
    // that runs after that source motion onset.
    const bool bInsideAuthoredGripAcquireEnvelope=bHandDrivenObject
        &&bCaptureOnly&&AuthoredGripAcquireDistanceCm
            >NumericalTouchToleranceCm
        &&SignedSurfaceDistance<=AuthoredGripAcquireDistanceCm;
    const double RequestedAlpha=ContactAlphaOverride>=0.0
        ?FMath::Clamp(ContactAlphaOverride,0.0,1.0)
        // Before source motion begins, only actual surface contact can create
        // an anchor. After onset, the authored grip envelope above may capture
        // the semantic hand position; acquired grasps persist through modest
        // retargeting offsets so the object does not freeze between frames.
        :((SignedSurfaceDistance<=NumericalTouchToleranceCm
                ||bInsideAuthoredGripAcquireEnvelope
                ||(bHandDrivenObject
                    &&(bGraspAlreadyAcquired||bOtherHandCanJoin)
                    &&SignedSurfaceDistance<=GraspRetentionDistanceCm))
            ?1.0:0.0);
    const double ContactAlpha=bContinuousInteractionGrasp
        ?FMath::Min(RequestedAlpha,GetInteractionHandAlpha(bLeft)):RequestedAlpha;
    OutContactAlpha=ContactAlpha;
    const bool bAnchorCaptureActive=bCaptureOnly&&bHandDrivenObject
        &&(ContactAlpha>KINDA_SMALL_NUMBER
            ||(ContactAlphaOverride<0.0&&bInsideAuthoredGripAcquireEnvelope));
    if(HandState&&bAnchorCaptureActive
        &&ContactSurfaceVertexIndex!=INDEX_NONE)
    {
        HandState->bHasSurfaceVertex=true;
        HandState->SurfaceVertexIndex=ContactSurfaceVertexIndex;
    }
    // When the grip weight reaches zero, the authored wrist becomes the
    // target. Still solve with the previous arm's bend and reach limits so
    // the final release frame cannot jump straight to another elbow branch.
    const bool bGuideUnloadedArm=bGroundedObjectInteraction&&bHandDrivenObject
        &&!bCaptureOnly&&!bInteractionFirstFrame&&HandState&&HandState->bHasObjectAnchor;
    if(ContactAlpha<=KINDA_SMALL_NUMBER&&!bAnchorCaptureActive&&!bGuideUnloadedArm)
    {
        if(HandState)
        {
            if(bCaptureOnly&&bHandDrivenObject&&HandState->bHasObjectAnchor)
            {
                ++HandState->LostContactFrames;
            }
            else if(!HandState->bHasObjectAnchor)HandState->Reset();
        }
        return true;
    }
    if(HandState&&bCaptureOnly)
    {
        HandState->LostContactFrames=0;
        // Keep the material vertex fixed. Its wrist-local position can still
        // change as the authored finger joints move between animation samples.
        if(!HandState->bHasWristToContactLocal
            ||(!bGroundedObjectInteraction&&!bContinuousInteractionGrasp
                &&HandState->bHasObjectAnchor&&HandState->bHasSurfaceVertex))
        {
            HandState->WristToContactLocal=WristActorTransform.GetRotation()
                .Inverse().RotateVector(ContactActor-WristActor);
            HandState->bHasWristToContactLocal=true;
        }
        if(!HandState->bHasWristRotationInObject)
        {
            if(bHasSourceGraspReference)
            {
                HandState->WristRotationInObject=GripTracks[Mesh==SourceSkeletalMesh?0:1].WristInObject[bLeft?0:1];
                HandState->SourceSemanticGripInObject=GripTracks[Mesh==SourceSkeletalMesh?0:1].SemanticInObject[bLeft?0:1];
                HandState->bHasSourceSemanticGrip=true;
            }
            else
                HandState->WristRotationInObject=(EffectiveObjectTransform.GetRotation().Inverse()
                    *WristActorTransform.GetRotation()).GetNormalized();
            HandState->bHasWristRotationInObject=true;
            // Constrain the distal palm frame (wrist_yaw), not wrist_roll on
            // the forearm. Only fingers below this frame retain the grasp;
            // the proximal wrist joints keep their authored articulation.
            for(int32 Bone=0;Bone<Ref.GetNum();++Bone)
            {
                for(int32 Parent=Ref.GetParentIndex(Bone);Parent!=INDEX_NONE;
                    Parent=Ref.GetParentIndex(Parent))
                {
                    if(Parent!=WristIndex)continue;
                    HandState->GraspDescendantRotations.Add(Bone,
                        Mesh->BoneSpaceTransforms[Bone].GetRotation());
                    break;
                }
            }
        }
        if(!bContinuousInteractionGrasp)
            WristToContactActor=WristActorTransform.GetRotation().RotateVector(HandState->WristToContactLocal);
        OutWristToContactActor=WristToContactActor;
    }
    if(!bContinuousInteractionGrasp&&HandState&&!bCaptureOnly&&!bGroundedObjectInteraction
        &&(!DesiredContactOverride||ContactAlpha>=0.99))
    {
        for(const auto& Entry:HandState->GraspDescendantRotations)
            Mesh->BoneSpaceTransforms[Entry.Key].SetRotation(FQuat::Slerp(
                Mesh->BoneSpaceTransforms[Entry.Key].GetRotation(),Entry.Value,
                ContactAlpha).GetNormalized());
        if(!HandState->GraspDescendantRotations.IsEmpty())
        {
            Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
        }
    }
    // Map the authored grip to the replacement object's corresponding face.
    // Scaling all three coordinates spreads the hands along a longer box and can
    // make an otherwise valid grip unreachable. Preserve tangential grip spacing
    // in centimetres, clamp it to the new face, and place the anchor on the
    // replacement surface. Never carry an approach gap into the object anchor.
    const FVector FaceRatios(
        FMath::Abs(Relative.X)/FMath::Max(SourceHalfExtent.X,1e-3),
        FMath::Abs(Relative.Y)/FMath::Max(SourceHalfExtent.Y,1e-3),
        FMath::Abs(Relative.Z)/FMath::Max(SourceHalfExtent.Z,1e-3));
    int32 FaceAxis=0;
    if(FaceRatios.Y>FaceRatios.X)FaceAxis=1;
    if(FaceRatios.Z>FaceRatios[FaceAxis])FaceAxis=2;
    double FaceSign=Relative[FaceAxis]<0.0?-1.0:1.0;
    // A grasp stays on the same physical face of an object. Reclassifying the
    // dominant box axis every frame made a hand jump from a side face to the
    // top/front face when two normalized distances crossed by a tiny amount.
    // That discontinuous wrist target caused the observed 100-degree elbow
    // snap during pickup. Capture the authored face on contact and keep it
    // until the hand actually leaves the object.
    if(HandState)
    {
        if(!HandState->bHasFace)
        {
            HandState->bHasFace=true;
            HandState->FaceAxis=FaceAxis;
            HandState->FaceSign=FaceSign;
        }
        FaceAxis=HandState->FaceAxis;
        FaceSign=HandState->FaceSign;
    }
    FVector MappedRelative=Relative;
    for(int32 Axis=0;Axis<3;++Axis)
    {
        if(Axis==FaceAxis)
        {
            MappedRelative[Axis]=FaceSign*ObjectLocalHalfExtent[Axis];
        }
        else
        {
            MappedRelative[Axis]=FMath::Clamp(
                Relative[Axis],-ObjectLocalHalfExtent[Axis],ObjectLocalHalfExtent[Axis]);
        }
    }
    if(HandState)
    {
        if(HandState->bHasObjectAnchor)
            MappedRelative=HandState->ObjectAnchorLocal-ObjectLocalCenter;
        else if(bHandDrivenObject&&bCaptureOnly&&bAnchorCaptureActive)
        {
            const FString ContactRole=Mesh==SourceSkeletalMesh?TEXT("source_object"):TEXT("target_object");
            const int32 PartIndex=ObjectRoles.IndexOfByKey(ContactRole);
            FVector SurfaceAnchor;
            if(!ObjectParts.IsValidIndex(PartIndex)||!ClosestPropSurface(
                ObjectParts[PartIndex],ContactLocal,SurfaceAnchor))return false;
            MappedRelative=SurfaceAnchor-ObjectLocalCenter;
            HandState->ObjectAnchorLocal=ObjectLocalCenter+MappedRelative;
            HandState->bHasObjectAnchor=true;
            HandState->LostContactFrames=0;
        }
        if(OutObjectAnchorLocal&&HandState->bHasObjectAnchor)
            *OutObjectAnchorLocal=HandState->ObjectAnchorLocal;
    }
    const FVector DesiredContactActor=DesiredContactOverride?*DesiredContactOverride
        :EffectiveObjectTransform.TransformPosition(ObjectLocalCenter+MappedRelative);
    OutDesiredContactActor=DesiredContactActor;
    // During approach/release, the contact correction is deliberately faded in
    // from the authored hand position. Validate against that same blended target;
    // comparing a partial solve with the final full-contact point reports the
    // remaining fade distance as a false IK error.
    const FVector DesiredContactForAlpha=FMath::Lerp(
        ContactActor,DesiredContactActor,ContactAlpha);
    // This pass captures or measures the fixed contact state from the untouched
    // pose. It deliberately changes neither the arm nor the object.
    if(bCaptureOnly)
    {
        OutContactErrorActor=DesiredContactForAlpha-ContactActor;
        OutContactErrorCm=OutContactErrorActor.Size();
        return true;
    }
    // The visible palm/contact centroid sits beyond the wrist joint. Solving the
    // wrist directly onto the box leaves the rendered hand one palm length away,
    // especially on G1 where roll/pitch/yaw links precede the palm. Preserve the
    // authored rigid wrist-to-palm vector and solve the wrist location that puts
    // the actual contact centroid on the scaled object target.
    // Transfer this frame's source palm orientation in object space. The
    // material contact remains fixed while the source's authored wrist motion
    // is retained; never freeze an approach pose or force a horizontal palm.
    // Solve wrist position using the same rotated contact lever.
    const bool bRigidWrist=bHandDrivenObject&&!bContinuousInteractionGrasp
        &&HandState&&HandState->bHasWristRotationInObject
        &&HandState->bHasWristToContactLocal;
    FQuat DesiredWristRotationCS=AuthoredWristCS.GetRotation();
    if(bGroundedObjectInteraction&&!WristRotationActorOverride)
    {
        // Preliminary arm/torso iterations use the motion's wrist rotation.
        // The final surface pass supplies the measured palm-patch rotation.
        const FQuat Preserved=GetGroundedWristRotation(
            Mesh,bLeft,EffectiveObjectTransform.GetRotation());
        DesiredWristRotationCS=(Mesh->GetRelativeTransform().GetRotation().Inverse()
            *Preserved).GetNormalized();
        if(HandState&&HandState->bHasWristToContactLocal)
        {
            WristToContactActor=Preserved.RotateVector(HandState->WristToContactLocal);
            OutWristToContactActor=WristToContactActor;
        }
    }
    else if(WristRotationActorOverride)
    {
        DesiredWristRotationCS=(Mesh->GetRelativeTransform().GetRotation().Inverse()
            *(*WristRotationActorOverride)).GetNormalized();
        // The supplied lever is measured on the palm patch in the supplied
        // orientation. Never replace it with the old nearest-finger anchor.
    }
    else if(bRigidWrist)
    {
        FQuat DesiredWristRotationActor=FQuat::Slerp(
            WristActorTransform.GetRotation(),
            (EffectiveObjectTransform.GetRotation()
                *HandState->WristRotationInObject).GetNormalized(),
            ContactAlpha).GetNormalized();
        const auto& Prior=InteractionPreviousFinalComponentPose[Mesh==SourceSkeletalMesh?0:1];
        if(!bInteractionFirstFrame&&Prior.IsValidIndex(WristIndex))
        {
            const FQuat PriorActor=Mesh->GetRelativeTransform().GetRotation()*Prior[WristIndex].GetRotation();
            const double Step=PriorActor.AngularDistance(DesiredWristRotationActor);
            const double Limit=FMath::DegreesToRadians(240./FMath::Max(double(FramesPerSecond),1.));
            if(Step>Limit)
                DesiredWristRotationActor=FQuat::Slerp(PriorActor,DesiredWristRotationActor,Limit/Step).GetNormalized();
        }
        DesiredWristRotationCS=(Mesh->GetRelativeTransform().GetRotation().Inverse()
            *DesiredWristRotationActor).GetNormalized();
        WristToContactActor=DesiredWristRotationActor.RotateVector(
            HandState->WristToContactLocal);
        OutWristToContactActor=WristToContactActor;
    }
    const FVector DesiredWristActor=DesiredContactActor-WristToContactActor;
    const FVector DesiredComponent=Mesh->GetRelativeTransform().InverseTransformPosition(DesiredWristActor);
    FVector Target=FMath::Lerp(WristCS.GetLocation(),DesiredComponent,ContactAlpha);

    // A point-only two-bone solve has two equally valid elbow configurations.
    // Near full extension the authored pole becomes numerically ambiguous, so a
    // release blend can cross the shoulder-wrist line and make the elbow bend
    // backwards for a few frames. Keep a small anatomical bend, preserve the
    // authored solve plane, and use the body's outward side only when that plane
    // is singular. This constrains rotations only; bone lengths remain those of
    // the skeletal asset.
    const double UpperLength=(ElbowCS.GetLocation()-ShoulderCS.GetLocation()).Size();
    const double LowerLength=(WristCS.GetLocation()-ElbowCS.GetLocation()).Size();
    const FVector ShoulderToTarget=Target-ShoulderCS.GetLocation();
    FVector Aim=ShoulderToTarget.GetSafeNormal();
    const bool bFollowPriorArm=bHandDrivenObject;
    const auto& LastArm=InteractionPreviousFinalComponentPose[Mesh==SourceSkeletalMesh?0:1];
    if(bFollowPriorArm&&!bInteractionFirstFrame&&!Aim.IsNearlyZero()
        &&LastArm.IsValidIndex(ShoulderIndex)&&LastArm.IsValidIndex(WristIndex))
    {
        const FVector PreviousAim=(LastArm[WristIndex].GetLocation()
            -LastArm[ShoulderIndex].GetLocation()).GetSafeNormal();
        if(!PreviousAim.IsNearlyZero())
        {
            // A legal bend can still swing the entire arm abruptly when the
            // contact patch changes. Constrain only outlying reaches, using
            // one reference for every IK refinement of this frame.
            const double Budget=FMath::DegreesToRadians(360./FMath::Max(1.,double(FramesPerSecond)));
            const double Angle=FMath::Acos(FMath::Clamp(FVector::DotProduct(PreviousAim,Aim),-1.,1.));
            if(Angle>Budget)
            {
                const FQuat Turn=FQuat::FindBetweenNormals(PreviousAim,Aim).GetNormalized();
                Aim=FQuat::Slerp(FQuat::Identity,Turn,Budget/Angle).RotateVector(PreviousAim);
            }
        }
    }
    const auto& ElbowLimit=GripTracks[Mesh==SourceSkeletalMesh?0:1].HingeLimits[bLeft?0:1];
    const double MaximumElbowBendDegrees=ElbowLimit.MaximumDegrees;
    const double MinimumElbowBendDegrees=FMath::Clamp(bContinuousInteractionGrasp?2.0:8.0,
        ElbowLimit.MinimumDegrees,MaximumElbowBendDegrees);
    // Use the same displayed joint-speed interval during IK and readback.
    const double MaximumElbowBendStepDegrees=
        MaximumElbowBendStepDegreesOverride>0.0
            ?MaximumElbowBendStepDegreesOverride
            :240./FMath::Max(1.,double(FramesPerSecond));
    if(!Aim.IsNearlyZero()&&UpperLength>1e-3&&LowerLength>1e-3)
    {
        const double CosBend=FMath::Clamp(
            (ShoulderToTarget.SizeSquared()-FMath::Square(UpperLength)
                -FMath::Square(LowerLength))
            /(2.0*UpperLength*LowerLength),-1.0,1.0);
        double BendDegrees=FMath::Clamp(FMath::RadiansToDegrees(FMath::Acos(CosBend)),
            MinimumElbowBendDegrees,MaximumElbowBendDegrees);
        // Near full extension, centimetres of wrist-target motion can map to
        // tens of degrees of elbow rotation. Bound the anatomical joint speed
        // and let the existing torso/root reach iterations absorb the residual
        // instead of asking the elbow to teleport. All refinement passes share
        // the interval around the preceding frame's final bend. Freezing the
        // first candidate angle prevented post-grounding IK from closing a
        // reachable grasp even when the required change was within that interval.
        if(HandState)
        {
            if(bContinuousInteractionGrasp&&bInteractionFirstFrame)
                HandState->bHasBend=false; // Initial pose has no preceding displayed frame.
            if(DesiredContactOverride==nullptr)
            {
                HandState->FrameMinimumBendDegrees=HandState->bHasBend
                    ?FMath::Max(MinimumElbowBendDegrees,
                        HandState->BendDegrees-MaximumElbowBendStepDegrees)
                    :MinimumElbowBendDegrees;
                HandState->FrameMaximumBendDegrees=HandState->bHasBend
                    ?FMath::Min(MaximumElbowBendDegrees,
                        HandState->BendDegrees+MaximumElbowBendStepDegrees)
                    :MaximumElbowBendDegrees;
            }
            BendDegrees=FMath::Clamp(BendDegrees,
                FMath::Clamp(HandState->FrameMinimumBendDegrees,MinimumElbowBendDegrees,MaximumElbowBendDegrees),
                FMath::Clamp(HandState->FrameMaximumBendDegrees,MinimumElbowBendDegrees,MaximumElbowBendDegrees));
            HandState->BendDegrees=BendDegrees;
            HandState->bHasBend=true;
        }
        const double BendRadians=FMath::DegreesToRadians(BendDegrees);
        const double LimitedReach=FMath::Sqrt(FMath::Max(0.0,
            FMath::Square(UpperLength)+FMath::Square(LowerLength)
            +2.0*UpperLength*LowerLength*FMath::Cos(BendRadians)));
        Target=ShoulderCS.GetLocation()+Aim*LimitedReach;
    }

    const FName OtherShoulder=ReplayLandmark(Mesh,HumanoidRig::SidedRole(!bLeft,TEXT("shoulder_base")));
    FVector Outward=OtherShoulder.IsNone() ? FVector::ZeroVector :
        ShoulderCS.GetLocation()-Mesh->GetSocketTransform(OtherShoulder,RTS_Component).GetLocation();
    Outward-=Aim*FVector::DotProduct(Outward,Aim);
    Outward=Outward.GetSafeNormal();
    FVector AuthoredPole=AuthoredElbowCS.GetLocation()-AuthoredShoulderCS.GetLocation();
    AuthoredPole-=Aim*FVector::DotProduct(AuthoredPole,Aim);
    double AuthoredPoleMagnitude=AuthoredPole.Size();
    AuthoredPole=AuthoredPole.GetSafeNormal();
    if(bContinuousInteractionGrasp)
    {
        // Preserve the authored hinge plane. Projecting the elbow position
        // onto a distant task aim can cross that axis and choose its opposite
        // branch even though the original elbow plane has not changed.
        const FVector NativeUpper=AuthoredElbowCS.GetLocation()-AuthoredShoulderCS.GetLocation();
        const FVector NativeLower=AuthoredWristCS.GetLocation()-AuthoredElbowCS.GetLocation();
        const FVector NativeNormal=FVector::CrossProduct(NativeUpper,NativeLower).GetSafeNormal();
        const FVector PlanePole=FVector::CrossProduct(Aim,NativeNormal).GetSafeNormal();
        if(!PlanePole.IsNearlyZero())AuthoredPole=PlanePole;
        const FVector NativeAim=(AuthoredWristCS.GetLocation()-AuthoredShoulderCS.GetLocation()).GetSafeNormal();
        AuthoredPoleMagnitude=(NativeUpper-NativeAim*FVector::DotProduct(NativeUpper,NativeAim)).Size();
    }
    // Preserve the animation's elbow plane when it points to the anatomical
    // outward side. Retargeted carry poses can put the authored pole on the
    // opposite side of the shoulder-wrist line; keeping that branch folds the
    // elbow inward despite a perfect two-bone pole-alignment score. Use the
    // body-outward vector to constrain the pole to the anatomical hemisphere.
    FVector PreferredPole=AuthoredPole;
    if(bRigidWrist&&!WristRotationActorOverride)
    {
        // Choose the elbow circle point closest to the source forearm direction
        // expressed in the semantic palm frame. Preserve the source gesture
        // while adapting limb lengths and task contacts to the robot.
        const FVector NativeForearm=GripTracks[Mesh==SourceSkeletalMesh?0:1].ForearmInWrist[bLeft?0:1];
        const FVector DesiredForearm=DesiredWristRotationCS.RotateVector(NativeForearm);
        const FVector PalmPole=(-DesiredForearm
            +Aim*FVector::DotProduct(DesiredForearm,Aim)).GetSafeNormal();
        if(!PalmPole.IsNearlyZero())PreferredPole=PalmPole;
    }
    if(PreferredPole.IsNearlyZero())PreferredPole=Outward;
    if(PreferredPole.IsNearlyZero())PreferredPole=FVector::UpVector;
    // The authored elbow plane is undefined as the arm crosses a straight
    // configuration and its normalized pole can reverse sign in one frame.
    // Keep the continuous branch selected by the preceding contact frame. Only
    // the first solve of a frame updates the history; torso/root refinement
    // passes reuse it rather than feeding their own IK result back as input.
    const bool bPreserveAuthoredPole=!bRigidWrist;
    const bool bContinuousArm=bContinuousInteractionGrasp||bFollowPriorArm;
    if(bContinuousArm&&HandState&&HandState->bHasPole
        &&FVector::DotProduct(PreferredPole,HandState->PoleDirection)<0.0)
        PreferredPole*=-1.0;
    if(HandState)
    {
        if(DesiredContactOverride==nullptr)
        {
            if(bPreserveAuthoredPole)
            {
                // The source motion already contains an intentional human elbow
                // plane.  A close replacement prop makes a point-only two-bone
                // solve underdetermined; forcing the pole toward body-outward
                // then turns a natural downward elbow into an upward fold.  Use
                // the current authored plane whenever it is well defined and
                // fall back to history only close to the shoulder-wrist axis.
                const double AuthoredPoleSingularityCm=bContinuousInteractionGrasp?3.0:1.0;
                if(AuthoredPoleMagnitude<=AuthoredPoleSingularityCm
                    &&HandState->bHasPole)
                    PreferredPole=HandState->PoleDirection;
                else if(HandState->bHasPole)
                    PreferredPole=FMath::Lerp(HandState->PoleDirection,
                        PreferredPole,0.75).GetSafeNormal();
            }
            else if(HandState->bHasPole)
            {
                if(!bRigidWrist&&FVector::DotProduct(PreferredPole,HandState->PoleDirection)<0.0)
                    PreferredPole*=-1.0;
                PreferredPole=FMath::Lerp(
                    HandState->PoleDirection,PreferredPole,0.35).GetSafeNormal();
            }
        }
        else if(HandState->bHasPole)
            PreferredPole=HandState->PoleDirection;
    }
    PreferredPole-=Aim*FVector::DotProduct(PreferredPole,Aim);
    PreferredPole=PreferredPole.GetSafeNormal();
    if(PreferredPole.IsNearlyZero())PreferredPole=Outward;
    if(PreferredPole.IsNearlyZero())PreferredPole=FVector::UpVector;
    if(bContinuousArm&&HandState&&HandState->bHasPole
        &&DesiredContactOverride==nullptr&&!bInteractionFirstFrame)
    {
        FVector Prior=HandState->PoleDirection-Aim*FVector::DotProduct(HandState->PoleDirection,Aim);
        Prior=Prior.GetSafeNormal();
        if(!Prior.IsNearlyZero())
        {
            const FQuat Turn=FQuat::FindBetweenNormals(Prior,PreferredPole).GetNormalized();
            const double Angle=Turn.GetAngle(),Limit=FMath::DegreesToRadians(5.0);
            if(Angle>Limit)PreferredPole=FQuat::Slerp(FQuat::Identity,Turn,Limit/Angle).RotateVector(Prior).GetSafeNormal();
        }
    }
    if(!Outward.IsNearlyZero()&&!bContinuousArm)
    {
        const double OutwardAlignment=FVector::DotProduct(PreferredPole,Outward);
        const double MinimumOutwardAlignment=bPreserveAuthoredPole?0.0:0.2;
        if(OutwardAlignment<MinimumOutwardAlignment)
        {
            FVector TangentialPole=PreferredPole-Outward*OutwardAlignment;
            if(TangentialPole.IsNearlyZero())TangentialPole=FVector::UpVector;
            TangentialPole-=Aim*FVector::DotProduct(TangentialPole,Aim);
            TangentialPole=TangentialPole.GetSafeNormal();
            PreferredPole=bPreserveAuthoredPole
                ?TangentialPole
                :(TangentialPole+Outward*0.25).GetSafeNormal();
        }
    }
    const FVector HingeAxis=Mesh->GetSocketTransform(Mesh->GetParentBone(Elbow),RTS_Component)
        .TransformVectorNoScale(ElbowLimit.AxisInParent);
    const FVector AnatomicalPole=FVector::CrossProduct(Aim,HingeAxis).GetSafeNormal();
    if(!AnatomicalPole.IsNearlyZero() && !(bGroundedObjectInteraction && HandState && HandState->bHasPole))
    {
        const double Alignment=FVector::DotProduct(PreferredPole,AnatomicalPole);
        if(Alignment<0.15)
            PreferredPole=(PreferredPole+AnatomicalPole*(0.15-Alignment)).GetSafeNormal();
    }
    if(HandState&&DesiredContactOverride==nullptr)
    {
        HandState->PoleDirection=PreferredPole;
        HandState->bHasPole=true;
    }
    const FVector JointTarget=ShoulderCS.GetLocation()
        +PreferredPole*(UpperLength+LowerLength);
    AnimationCore::SolveTwoBoneIK(ShoulderCS,ElbowCS,WristCS,
        JointTarget,Target,false,1.0f,1.0f);
    FVector SolvedPole=ElbowCS.GetLocation()-ShoulderCS.GetLocation();
    SolvedPole-=Aim*FVector::DotProduct(SolvedPole,Aim);
    const double PoleAlignment=(SolvedPole.IsNearlyZero()||PreferredPole.IsNearlyZero())
        ?1.0:FVector::DotProduct(SolvedPole.GetSafeNormal(),PreferredPole);
    double* StoredPoleAlignment=nullptr;
    if(Mesh==SourceSkeletalMesh)
        StoredPoleAlignment=bLeft?&GripTracks[0].LeftElbowPoleAlignment:&GripTracks[0].RightElbowPoleAlignment;
    else if(Mesh==TargetSkeletalMesh)
        StoredPoleAlignment=bLeft?&GripTracks[1].LeftElbowPoleAlignment:&GripTracks[1].RightElbowPoleAlignment;
    if(StoredPoleAlignment)*StoredPoleAlignment=FMath::Min(*StoredPoleAlignment,PoleAlignment);
    const FVector AuthoredUpper=(AuthoredElbowCS.GetLocation()-AuthoredShoulderCS.GetLocation()).GetSafeNormal();
    const FVector SolvedUpper=(ElbowCS.GetLocation()-ShoulderCS.GetLocation()).GetSafeNormal();
    const FVector AuthoredLower=(AuthoredWristCS.GetLocation()-AuthoredElbowCS.GetLocation()).GetSafeNormal();
    const FVector SolvedLower=(WristCS.GetLocation()-ElbowCS.GetLocation()).GetSafeNormal();
    const auto BoneRotation=[&](const FQuat& Original,const FVector& NativeAxis,
        const FVector& SolvedAxis,const int32 BoneIndex)
    {
        const FQuat Desired=(FQuat::FindBetweenNormals(NativeAxis,SolvedAxis)*Original).GetNormalized();
        const auto& Previous=InteractionPreviousFinalComponentPose[Mesh==SourceSkeletalMesh?0:1];
        if(!bContinuousArm||bInteractionFirstFrame||!Previous.IsValidIndex(BoneIndex))return Desired;
        const FQuat Prior=Previous[BoneIndex].GetRotation();
        if(Prior.AngularDistance(Desired)<=FMath::DegreesToRadians(12.0))return Desired;
        // Near an antiparallel target the shortest-arc axis is undefined. Move
        // the previous frame's rotation onto the CURRENT local bone axis,
        // then advance only its axial twist toward the authored solution.
        // Both candidates map that same axis exactly, so this keeps IK closure.
        const FVector LocalAxis=Original.UnrotateVector(NativeAxis);
        const FQuat Stable=(FQuat::FindBetweenNormals(Prior.RotateVector(LocalAxis),SolvedAxis)*Prior).GetNormalized();
        const double Twist=Stable.AngularDistance(Desired),Limit=FMath::DegreesToRadians(3.0);
        return FQuat::Slerp(Stable,Desired,Twist>Limit?Limit/Twist:1.0).GetNormalized();
    };
    if(!AuthoredUpper.IsNearlyZero()&&!SolvedUpper.IsNearlyZero())
    {
        ShoulderCS.SetRotation(BoneRotation(AuthoredShoulderCS.GetRotation(),AuthoredUpper,SolvedUpper,ShoulderIndex));
        const FVector PredictedAxis=(ShoulderCS.GetRotation()*AuthoredShoulderCS.GetRotation().Inverse())
            .RotateVector(HingeAxis);
        const FVector ReferenceAxis=FVector::VectorPlaneProject(PredictedAxis,SolvedUpper).GetSafeNormal();
        const FVector SolvedBend=FVector::CrossProduct(SolvedUpper,SolvedLower).GetSafeNormal();
        if(!ReferenceAxis.IsNearlyZero()&&!SolvedBend.IsNearlyZero())
        {
            // Axial shoulder twist can align the elbow's positive branch
            // without moving either the elbow centre or the contact wrist.
            const double Turn=FMath::Atan2(FVector::DotProduct(
                FVector::CrossProduct(ReferenceAxis,SolvedBend),SolvedUpper),
                FVector::DotProduct(ReferenceAxis,SolvedBend));
            const double Cone=FMath::Acos(.25);
            const double Correction=Turn-FMath::Clamp(Turn,-Cone,Cone);
            ShoulderCS.SetRotation((FQuat(SolvedUpper,Correction)*ShoulderCS.GetRotation()).GetNormalized());
        }
    }
    if(!AuthoredLower.IsNearlyZero()&&!SolvedLower.IsNearlyZero())
        ElbowCS.SetRotation(BoneRotation(AuthoredElbowCS.GetRotation(),AuthoredLower,SolvedLower,ElbowIndex));
    // Counter-rotate the wrist against the solved elbow. Otherwise the unchanged
    // local wrist rotation inherits the elbow correction and swings the palm away
    // even though the elbow and wrist joint locations look correct.
    WristCS.SetRotation(DesiredWristRotationCS);
    const int32 ShoulderParent=Ref.GetParentIndex(ShoulderIndex);
    const FTransform ParentCS=ShoulderParent!=INDEX_NONE
        ?Mesh->GetSocketTransform(Ref.GetBoneName(ShoulderParent),RTS_Component)
        :FTransform::Identity;
    Mesh->BoneSpaceTransforms[ShoulderIndex].SetRotation(
        ShoulderCS.GetRelativeTransform(ParentCS).GetRotation());
    Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
    const FTransform ElbowParentCS=Mesh->GetSocketTransform(
        Ref.GetBoneName(Ref.GetParentIndex(ElbowIndex)),RTS_Component);
    Mesh->BoneSpaceTransforms[ElbowIndex].SetRotation(
        ElbowCS.GetRelativeTransform(ElbowParentCS).GetRotation());
    Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
    Mesh->BoneSpaceTransforms[WristIndex].SetRotation(
        WristCS.GetRelativeTransform(
            Mesh->GetSocketTransform(Ref.GetBoneName(
                Ref.GetParentIndex(WristIndex)),RTS_Component)).GetRotation());
    Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
    // Surface vertices were sampled from the untouched authored pose at the
    // start of this frame. Refresh them after the arm solve before deriving a
    // wrist correction; otherwise the wrist chases a stale pre-IK palm point.
    if(bHandDrivenObject&&(!HandState||!HandState->bHasObjectAnchor)
        &&!RefreshHandSurfaceVertices(Mesh))return false;

    // The elbow solve can place the wrist joint correctly while the rendered
    // palm still swings away from the prop. Lock the actual wrist-to-contact
    // direction in component space, then write the compensating wrist rotation.
    // This changes no anatomical bone length and keeps finger articulation from
    // the authored pose intact below the wrist.
    const FVector SolvedWristComponent=
        Mesh->GetSocketTransform(Wrist,RTS_Component).GetLocation();
    const FVector SolvedContactComponent=Mesh->GetRelativeTransform()
        .InverseTransformPosition(ContactPointActor());
    const FVector CurrentPalmVector=SolvedContactComponent-SolvedWristComponent;
    const FVector DesiredPalmVector=Mesh->GetRelativeTransform()
        .InverseTransformVectorNoScale(WristToContactActor);
    if(!bGroundedObjectInteraction&&!WristRotationActorOverride&&!bRigidWrist
        &&!CurrentPalmVector.IsNearlyZero()&&!DesiredPalmVector.IsNearlyZero())
    {
        const FQuat PalmDelta=FQuat::FindBetweenNormals(
            CurrentPalmVector.GetSafeNormal(),DesiredPalmVector.GetSafeNormal()).GetNormalized();
        FTransform CorrectedWristCS=Mesh->GetSocketTransform(Wrist,RTS_Component);
        CorrectedWristCS.SetRotation(
            (PalmDelta*CorrectedWristCS.GetRotation()).GetNormalized());
        const FTransform WristParentCS=Mesh->GetSocketTransform(
            Ref.GetBoneName(Ref.GetParentIndex(WristIndex)),RTS_Component);
        Mesh->BoneSpaceTransforms[WristIndex].SetRotation(
            CorrectedWristCS.GetRelativeTransform(WristParentCS).GetRotation());
        Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
        if(bHandDrivenObject&&(!HandState||!HandState->bHasObjectAnchor)
            &&!RefreshHandSurfaceVertices(Mesh))return false;
    }
    OutContactErrorActor=DesiredContactForAlpha-ContactPointActor();
    OutContactErrorCm=OutContactErrorActor.Size();
    // A grasp constrains the hand to an object surface, not to one exact UV
    // coordinate copied from the source prop. If the elbow-rate limit makes
    // that coordinate unreachable, keep the captured physical face and slide
    // the palm tangentially to the closest reachable point. The face-normal
    // coordinate remains fixed, so the hand still contacts the same surface.
    if(!bHandDrivenObject&&bAllowTangentialSlide&&ContactAlpha>=0.99&&OutContactErrorCm>2.0)
    {
        FVector TangentialErrorLocal=EffectiveObjectTransform
            .InverseTransformVectorNoScale(OutContactErrorActor);
        TangentialErrorLocal[FaceAxis]=0.0;
        if(!TangentialErrorLocal.IsNearlyZero(0.25f))
        {
            FVector AdjustedRelative=EffectiveObjectTransform
                .InverseTransformPosition(DesiredContactActor)-ObjectLocalCenter;
            for(int32 Axis=0;Axis<3;++Axis)if(Axis!=FaceAxis)
                AdjustedRelative[Axis]=FMath::Clamp(
                    AdjustedRelative[Axis]-TangentialErrorLocal[Axis],
                    -ObjectLocalHalfExtent[Axis],ObjectLocalHalfExtent[Axis]);
            // Tangential sliding is a contact solve, so persist the slid point
            // as the hand's actual object-space anchor. Keeping the old anchor
            // made the IK appear to reach the surface, then the final hand-led
            // object refit pulled the box back toward the stale point and left
            // both hands floating away from it.
            if(HandState&&HandState->bHasObjectAnchor)
            {
                HandState->ObjectAnchorLocal=ObjectLocalCenter+AdjustedRelative;
                if(OutObjectAnchorLocal)
                    *OutObjectAnchorLocal=HandState->ObjectAnchorLocal;
            }
            const FVector AdjustedDesiredContactActor=EffectiveObjectTransform
                .TransformPosition(ObjectLocalCenter+AdjustedRelative);
            return ApplyTaskObjectHandIK(Mesh,ObjectTransform,ObjectLocalCenter,
                ObjectLocalHalfExtent,bLeft,OutContactErrorCm,
                OutContactAlpha,OutContactErrorActor,OutDesiredContactActor,
                OutWristToContactActor,&AdjustedDesiredContactActor,
                &WristToContactActor,ContactAlpha,false);
        }
    }
    return true;
}

void AG1ReplayActor::ResolveBoxHandPenetration(UPoseableMeshComponent* Mesh)
{
    if(bPreserveTaskAuthoredPose)return;
    if(!Mesh||!Mesh->IsVisible()||(!bGroundedObjectInteraction&&!bHandDrivenObject))return;
    const bool bSource=Mesh==SourceSkeletalMesh;
    if(!ShouldAdaptTaskHands())return;
    if(bGroundedObjectInteraction)RestoreGroundedHandPose(Mesh);
    for(int32 I=0;I<ObjectParts.Num();++I)
    {
        if(!ObjectRoles[I].Equals(bSource?TEXT("source_object"):TEXT("target_object"),
            ESearchCase::IgnoreCase))continue;
        const bool bBox=ObjectHasBoxSurface[I];
        const double CarrierWeight=CarriedBodyWeight(TaskObjectLatchStates[I],InteractionSample);
        if(!bGroundedObjectInteraction&&!bBox&&CarrierWeight<=KINDA_SMALL_NUMBER)continue;
        FTransform Effective=ObjectParts[I]->GetComponentTransform()
            .GetRelativeTransform(GetActorTransform());
        FTransform Authored=Effective;
        Authored.SetLocation(Effective.GetLocation()-TaskObjectOffset);
        const FVector Half=ObjectLocalHalfExtents[I];
        // Grounding and final arm closure can change the visible body after
        // its preliminary reach projection. Resolve that actual pose while
        // the hands own the box, before the final hand-surface pass.
        if(bHandDrivenObject&&!bGroundedObjectInteraction)
        {
            auto& Latch=TaskObjectLatchStates[I];
            const double Ownership=GetObjectHandOwnershipAlpha(Latch,InteractionSample)
                *Latch.TemporalGripAlpha;
            if(Ownership>KINDA_SMALL_NUMBER)
            {
                FVector Adjustment=FVector::ZeroVector;
                if(CarrierWeight>KINDA_SMALL_NUMBER)
                {
                    const FVector Reach=ProjectHeldObjectToReach(Mesh,Authored,true)-Authored.GetLocation();
                    Adjustment+=Reach.GetClampedToMaxSize(6.0)*Ownership;
                }
                if(bBox)
                {
                    FTransform Candidate=Authored;
                    Candidate.AddToTranslation(Adjustment);
                    Adjustment+=HeldBoxBodySeparation(Mesh,I,Candidate)*Ownership;
                }
                if(!bContinuousInteractionGrasp)
                {
                    // Regularize the correction with respect to the moving
                    // demonstration, so route motion does not count as jitter.
                    // Repeated arm/grounding passes share this frame's budget.
                    const FTransform ActorWorld=GetActorTransform();
                    const FVector RequestedWorld=ActorWorld.TransformPosition(
                        Effective.GetLocation()+Adjustment);
                    const FVector RequestedCorrection=(RequestedWorld-Latch.CarryNominalWorld)
                        .GetClampedToMaxSize(24.0*Ownership);
                    const double Fps=FMath::Max(double(FramesPerSecond),1.0);
                    const double FrameStep=FMath::Lerp(85.0,22.0,CarrierWeight)/Fps;
                    const FVector Remaining=RequestedCorrection-Latch.PreviousCarryCorrectionWorld;
                    FVector Step=Remaining.GetClampedToMaxSize(FrameStep);
                    if(CarrierWeight>KINDA_SMALL_NUMBER)
                    {
                        // Bound the change introduced by contact refinement.
                        // The carrier's translation and turn pass through directly.
                        const double ContactDemand=FMath::SmoothStep(.5,2.5,Remaining.Size());
                        const double CarryAccel=FMath::Lerp(.09,.18,ContactDemand);
                        const double AccelBudget=FMath::Lerp(8.,CarryAccel,CarrierWeight)*FMath::Square(30./Fps);
                        Step=Latch.PreviousCarryCorrectionStep+(Step-Latch.PreviousCarryCorrectionStep)
                            .GetClampedToMaxSize(AccelBudget);
                        // A change of contact may invalidate the old correction
                        // velocity. Keep progress between the old correction and
                        // the new feasible target, including when they coincide.
                        const FVector Halfway=0.5*Remaining;
                        Step=Halfway+(Step-Halfway).GetClampedToMaxSize(Halfway.Size());
                    }
                    Latch.CarryCorrectionWorld=(Latch.PreviousCarryCorrectionWorld
                        +Step.GetClampedToMaxSize(FrameStep))
                        .GetClampedToMaxSize(24.0*Ownership);
                    Latch.CarryCorrectionStep=Latch.CarryCorrectionWorld-Latch.PreviousCarryCorrectionWorld;
                    Adjustment=ActorWorld.InverseTransformPosition(
                        Latch.CarryNominalWorld+Latch.CarryCorrectionWorld)-Effective.GetLocation();
                }
                // Apply the computed prop correction continuously. The
                // threshold only avoids repeating the arm solve for tiny moves.
                Effective.AddToTranslation(Adjustment);
                Authored.AddToTranslation(Adjustment);
                ObjectParts[I]->SetRelativeLocation(Effective.GetLocation());
                if(!Adjustment.IsNearlyZero(0.05))
                {
                    auto& Grip=GripTracks[bSource?0:1];
                    for(bool bLeft : {true,false})
                    {
                        auto& Hand=bLeft?Grip.LeftHandState:Grip.RightHandState;
                        if(!Hand.bHasObjectAnchor)continue;
                        double& ErrorCm=bLeft?Grip.LeftHandContactErrorCm:Grip.RightHandContactErrorCm;
                        double& Alpha=bLeft?Grip.LeftHandContactAlpha:Grip.RightHandContactAlpha;
                        FVector& ContactError=bLeft?Grip.LeftHandContactErrorActor:Grip.RightHandContactErrorActor;
                        FVector& Desired=bLeft?Grip.LeftHandDesiredContactActor:Grip.RightHandDesiredContactActor;
                        FVector& Lever=bLeft?Grip.LeftWristToContactActor:Grip.RightWristToContactActor;
                        const FVector Target=Effective.TransformPosition(Hand.ObjectAnchorLocal);
                        ApplyTaskObjectHandIK(Mesh,Authored,ObjectLocalCenters[I],Half,bLeft,ErrorCm,Alpha,
                            ContactError,Desired,Lever,&Target,nullptr,Alpha,false);
                    }
                    CacheHandDrivenObjectWorldTransform(I,Authored,true,false);
                }
            }
        }
        if(!bGroundedObjectInteraction&&!bBox)continue;
        // Re-skin after each solve: preserving wrist orientation and the
        // bounded elbow step can leave a small residual after an initial
        // projection. Converged hands stop immediately on the next pass.
        const bool bFullContact=TaskObjectLatchStates.IsValidIndex(I)
            &&GetTemporalGripAlpha(TaskObjectLatchStates[I],InteractionSample)>=0.99;
        if(bGroundedObjectInteraction)
        {
            const double Alpha=GetTemporalGripAlpha(TaskObjectLatchStates[I],InteractionSample);
            FVector Residual=FVector::ZeroVector;
            for(int32 Iteration=0;Iteration<3;++Iteration)
            {
                if(Iteration>0)
                {
                    if(Residual.Size()<.2)break;
                    if(!ApplyTaskObjectTorsoReach(Mesh,.35*Residual))break;
                }
                Residual=FVector::ZeroVector;
                for(const bool bLeft:{true,false})
                {
                    if(!RefreshHandSurfaceVertices(Mesh,true))return;
                    const FVector PalmReach=FitGroundedPalmPatch(Mesh,I,Effective,Alpha,bLeft);
                    Residual+=PalmReach;
                    ClearGroundedDigits(Mesh,I,Effective,Alpha,bLeft,PalmReach);
                }
            }
        }
        for(int32 Pass=0;Pass<6;++Pass)
        {
            if(!RefreshHandSurfaceVertices(Mesh,true))return;
            bool bCorrected=false;
            const FHandSurfaceVertexCache& Cache=bSource
                ?SourceHandSurfaceCache:TargetHandSurfaceCache;
            const FTransform MeshToActor=Mesh->GetComponentTransform().GetRelativeTransform(GetActorTransform());
            for(const bool bLeft:{true,false})
            {
                const FReplayArmLandmarks Arm(Mesh,bLeft);
                const FName Wrist=Arm.Wrist;
                if (Wrist.IsNone()) continue;
                FHandContactState& Hand=bSource
                    ?(bLeft?GripTracks[0].LeftHandState:GripTracks[0].RightHandState)
                    :(bLeft?GripTracks[1].LeftHandState:GripTracks[1].RightHandState);
                const FTransform W=Mesh->GetSocketTransform(Wrist,RTS_Actor);
                const FVector WristLocal=Effective.InverseTransformPosition(W.GetLocation())
                    -ObjectLocalCenters[I];
                int32 Face=0;
                for(int32 Axis=1;Axis<3;++Axis)
                    if(FMath::Abs(WristLocal[Axis])/FMath::Max(Half[Axis],1e-3)
                        >FMath::Abs(WristLocal[Face])/FMath::Max(Half[Face],1e-3))
                        Face=Axis;
                double Sign=WristLocal[Face]<0.0?-1.0:1.0;
                if(Hand.bHasFace){Face=Hand.FaceAxis;Sign=Hand.FaceSign;}
                if(bGroundedObjectInteraction&&Hand.PalmFaceAxis!=INDEX_NONE)
                {Face=Hand.PalmFaceAxis;Sign=Hand.PalmFaceSign;}
                double RequiredShift=0.0;
                double MinimumSignedDistance=DBL_MAX;
                bool bPenetrates=false;
                double FaceShift[6]{};
                const double AllowedDepth=bGroundedObjectInteraction?0.04:0.8;
                const TArray<int32>& Vertices=bLeft
                    ?Cache.LeftVertexIndices:Cache.RightVertexIndices;
                for(const int32 Vertex:Vertices)
                {
                    const FVector Position=MeshToActor.TransformPosition(FVector(Cache.SkinnedPositions[Vertex]));
                    const FVector Local=Effective.InverseTransformPosition(Position)-ObjectLocalCenters[I];
                    const FVector Q=Local.GetAbs()-Half;
                    if(Q.GetMax() < -AllowedDepth)
                    {
                        for(int32 Axis=0;Axis<3;++Axis)
                        {
                            FaceShift[Axis]=FMath::Max(FaceShift[Axis],Half[Axis]-Local[Axis]-AllowedDepth);
                            FaceShift[Axis+3]=FMath::Max(FaceShift[Axis+3],Half[Axis]+Local[Axis]-AllowedDepth);
                        }
                    }
                    const double SignedDistance=FVector(
                        FMath::Max(Q.X,0.0),FMath::Max(Q.Y,0.0),FMath::Max(Q.Z,0.0)).Size()
                        +FMath::Min(FMath::Max3(Q.X,Q.Y,Q.Z),0.0);
                    MinimumSignedDistance=FMath::Min(MinimumSignedDistance,SignedDistance);
                    if(bGroundedObjectInteraction)continue;
                    bool bWithinFace=true;
                    for(int32 Axis=0;Axis<3;++Axis)if(Axis!=Face)
                        bWithinFace&=FMath::Abs(Local[Axis])<=Half[Axis]+0.02;
                    if(!bWithinFace)continue;
                    const FVector Inside=Half-Local.GetAbs();
                    bPenetrates|=Inside.GetMin()>AllowedDepth;
                    RequiredShift=FMath::Max(RequiredShift,Half[Face]-Sign*Local[Face]-AllowedDepth);
                }
                if(FaceShift[0]>0.)
                {
                    // An edge or corner may have a much nearer escape face
                    // than the captured grip plane. Pick one direction for
                    // the whole hand, retaining its wrist pose and finger shape.
                    const int32 ContactFace=Sign>0.?Face:Face+3;
                    int32 Best=INDEX_NONE;
                    double BestCost=DBL_MAX;
                    for(int32 Side=0;Side<6;++Side)
                    {
                        FVector Outward=FVector::ZeroVector;
                        Outward[Side%3]=Side<3?1.:-1.;
                        if(bGroundedObjectInteraction&&Effective.TransformVectorNoScale(Outward).Z<-.8)continue;
                        const double Cost=FaceShift[Side]+(bFullContact&&Side!=ContactFace?.25:0.);
                        if(Cost<BestCost){Best=Side;BestCost=Cost;}
                    }
                    Face=Best%3;
                    Sign=Best<3?1.:-1.;
                    RequiredShift=FaceShift[Best];
                    bPenetrates=true;
                }
                // Resolve interference after the dedicated palm-area fit.
                if(!bPenetrates)continue;
                if(RequiredShift<=0.02)continue;
                // Collision is a unilateral constraint, including approach and
                // release. The arm may not realize the shortest local escape
                // because its reach and hinge motion are bounded.
                const FVector Lever=Hand.bHasWristToContactLocal
                    ?W.GetRotation().RotateVector(Hand.WristToContactLocal):FVector::ZeroVector;
                const FQuat PreservedWrist=W.GetRotation();
                const auto TryEscape=[&](int32 Axis,double Direction,double Shift)
                {
                    FVector NormalLocal=FVector::ZeroVector;NormalLocal[Axis]=Direction;
                    const FVector Delta=Effective.TransformVectorNoScale(NormalLocal)*Shift;
                    const FVector Desired=W.GetLocation()+Lever+Delta;
                    double ErrorCm=0.0,Alpha=0.0;
                    FVector ErrorActor,DesiredActor,SolvedLever;
                    ApplyTaskObjectHandIK(Mesh,Authored,ObjectLocalCenters[I],Half,
                        bLeft,ErrorCm,Alpha,ErrorActor,DesiredActor,SolvedLever,
                        &Desired,&Lever,1.0,false,false,nullptr,0.0,0.0,
                        &PreservedWrist);
                    if(!bGroundedObjectInteraction)return 0.;
                    RefreshHandSurfaceVertices(Mesh,true);
                    double AfterDistance=DBL_MAX;
                    for(const int32 Vertex:Vertices)
                    {
                        const FVector Position=MeshToActor.TransformPosition(FVector(Cache.SkinnedPositions[Vertex]));
                        const FVector Q=(Effective.InverseTransformPosition(Position)
                            -ObjectLocalCenters[I]).GetAbs()-Half;
                        const double D=FVector(FMath::Max(Q.X,0.0),
                            FMath::Max(Q.Y,0.0),FMath::Max(Q.Z,0.0)).Size()
                            +FMath::Min(FMath::Max3(Q.X,Q.Y,Q.Z),0.0);
                        AfterDistance=FMath::Min(AfterDistance,D);
                    }
                    return AfterDistance;
                };
                if(!bGroundedObjectInteraction)
                {
                    TryEscape(Face,Sign,RequiredShift);
                    bCorrected=true;
                    continue;
                }
                const TArray<FTransform> BeforePose=Mesh->BoneSpaceTransforms;
                const FHandContactState BeforeHand=Hand;
                auto BestPose=BeforePose;
                auto BestHand=BeforeHand;
                double BestDistance=MinimumSignedDistance;
                const auto Restore=[&](const TArray<FTransform>& Pose,const FHandContactState& State)
                {
                    Mesh->BoneSpaceTransforms=Pose;
                    Hand=State;
                    Mesh->MarkRefreshTransformDirty();
                    Mesh->RefreshBoneTransforms();
                };
                const auto Compare=[&](double Distance)
                {
                    if(Distance<=BestDistance+1.e-4)return;
                    BestDistance=Distance;
                    BestPose=Mesh->BoneSpaceTransforms;
                    BestHand=Hand;
                };
                Compare(TryEscape(Face,Sign,RequiredShift));
                if(BestDistance<-.1)
                {
                    for(int32 Side=0;Side<6&&BestDistance<-.1;++Side)
                    {
                        if(Side==Face+(Sign<0.?3:0)||FaceShift[Side]<=.02)continue;
                        // An escape through the supported underside would
                        // put the hand in the floor.
                        FVector Direction=FVector::ZeroVector;
                        Direction[Side%3]=Side<3?1.:-1.;
                        if(Effective.TransformVectorNoScale(Direction).Z<-.8)continue;
                        Restore(BeforePose,BeforeHand);
                        Compare(TryEscape(Side%3,Direction[Side%3],FaceShift[Side]));
                    }
                }
                Restore(BestPose,BestHand);
                RefreshHandSurfaceVertices(Mesh,true);
                bCorrected|=BestDistance>MinimumSignedDistance+1.e-4;
            }
            if(!bCorrected)break;
        }
    }
}

namespace
{
// Express the trunk in its own sagittal plane. Anatomical landmarks make
// this independent of mesh yaw, joint-local axes and the length of the trunk.
bool CarryTrunkFrame(UPoseableMeshComponent* Mesh, FVector& Pelvis, FVector& Shoulders,
    FVector& Right, double& Pitch)
{
    const FName PelvisBone=ReplayLandmark(Mesh,TEXT("pelvis"));
    const FName LeftBone=FReplayArmLandmarks(Mesh,true).Base;
    const FName RightBone=FReplayArmLandmarks(Mesh,false).Base;
    if(Mesh->GetBoneIndex(PelvisBone)==INDEX_NONE||Mesh->GetBoneIndex(LeftBone)==INDEX_NONE
        ||Mesh->GetBoneIndex(RightBone)==INDEX_NONE)return false;
    Pelvis=Mesh->GetSocketLocation(PelvisBone);
    const FVector LeftShoulder=Mesh->GetSocketLocation(LeftBone);
    const FVector RightShoulder=Mesh->GetSocketLocation(RightBone);
    Shoulders=(LeftShoulder+RightShoulder)*0.5;
    Right=(RightShoulder-LeftShoulder).GetSafeNormal2D();
    if(Right.IsNearlyZero())return false;
    const FVector Trunk=Shoulders-Pelvis;
    const double Forward=FVector::DotProduct(Trunk,FVector::CrossProduct(Right,FVector::UpVector));
    if(FMath::Square(Forward)+FMath::Square(Trunk.Z)<KINDA_SMALL_NUMBER)return false;
    Pitch=FMath::Atan2(Forward,Trunk.Z);
    return true;
}

void MatchCarriedTrunkPitch(UPoseableMeshComponent* Reference,UPoseableMeshComponent* Mesh,
    const int32 TorsoIndex,const double Weight)
{
    if(Weight<=KINDA_SMALL_NUMBER||Reference==Mesh||!Mesh->BoneSpaceTransforms.IsValidIndex(TorsoIndex))return;
    FVector Pelvis,Shoulders,Right;
    double SourcePitch,TargetPitch;
    if(!CarryTrunkFrame(Reference,Pelvis,Shoulders,Right,SourcePitch)
        ||!CarryTrunkFrame(Mesh,Pelvis,Shoulders,Right,TargetPitch))return;
    const double Difference=FMath::FindDeltaAngleRadians(TargetPitch,SourcePitch);
    const double FreeRange=FMath::DegreesToRadians(4.0);
    const double Wanted=TargetPitch+0.8*Weight*
        (Difference-FMath::Clamp(Difference,-FreeRange,FreeRange));
    const FName Torso=Mesh->GetBoneName(TorsoIndex);
    for(int32 Iteration=0;Iteration<3;++Iteration)
    {
        const double Error=FMath::FindDeltaAngleRadians(TargetPitch,Wanted);
        if(FMath::Abs(Error)<FMath::DegreesToRadians(.05))break;
        const FVector Axis=Mesh->GetSocketQuaternion(Torso).UnrotateVector(Right).GetSafeNormal();
        const FQuat Base=Mesh->BoneSpaceTransforms[TorsoIndex].GetRotation();
        const auto Rotate=[&](double Angle)
        {
            Mesh->BoneSpaceTransforms[TorsoIndex].SetRotation((Base*FQuat(Axis,Angle)).GetNormalized());
            Mesh->MarkRefreshTransformDirty();
            Mesh->RefreshBoneTransforms();
        };
        // Measure how this imported waist moves the actual shoulder bases.
        // The pelvis-to-shoulder angle need not turn one-to-one with the waist.
        const double Probe=FMath::DegreesToRadians(.5);
        Rotate(Probe);
        double ProbedPitch=TargetPitch;
        bool Valid=CarryTrunkFrame(Mesh,Pelvis,Shoulders,Right,ProbedPitch);
        const double Slope=FMath::FindDeltaAngleRadians(TargetPitch,ProbedPitch)/Probe;
        if(!Valid||FMath::Abs(Slope)<.05){Rotate(0.);break;}
        Rotate(FMath::Clamp(Error/Slope,-.6,.6));
        if(!CarryTrunkFrame(Mesh,Pelvis,Shoulders,Right,TargetPitch))break;
    }
}
}

void AG1ReplayActor::AlignCarriedTrunk(UPoseableMeshComponent* Mesh,int32 PartIndex,double Sample)
{
    if(Mesh==SourceSkeletalMesh||bPreserveTaskAuthoredPose||!bHandDrivenObject||bGroundedObjectInteraction
        ||bContinuousInteractionGrasp||!TaskObjectLatchStates.IsValidIndex(PartIndex))return;
    auto& Grip=GripTracks[1];
    const int32 Torso=Mesh->GetBoneIndex(ReplayLandmark(Mesh,TEXT("reach_torso")));
    if(!Grip.bTorsoAuthoredValid||!Mesh->BoneSpaceTransforms.IsValidIndex(Torso))return;
    const auto& Latch=TaskObjectLatchStates[PartIndex];
    const double Weight=GetObjectHandOwnershipAlpha(Latch,Sample)*Latch.TemporalGripAlpha;
    if(Weight<=KINDA_SMALL_NUMBER)return;
    MatchCarriedTrunkPitch(SourceSkeletalMesh,Mesh,Torso,Weight);
    Grip.TorsoAuthoredLocalRotation=Mesh->BoneSpaceTransforms[Torso].GetRotation();
}

bool AG1ReplayActor::ApplyTaskObjectTorsoReach(UPoseableMeshComponent* Mesh,
    const FVector& ReachErrorActor)
{
    if(bPreserveTaskAuthoredPose)return true;
    // Grounded props cannot follow the hands to absorb the residual. The
    // post-grounding solver halves its step and requires 0.05 cm convergence;
    // a 0.25 cm per-axis dead zone stopped it before material contact closed.
    const int32 ObjectIndex=bHandDrivenObject&&!bContinuousInteractionGrasp
        ?ObjectRoles.IndexOfByKey(Mesh==SourceSkeletalMesh?TEXT("source_object"):TEXT("target_object"))
        :INDEX_NONE;
    const bool bPickupReach=TaskObjectLatchStates.IsValidIndex(ObjectIndex)
        &&TaskObjectLatchStates[ObjectIndex].TemporalGripAlpha>KINDA_SMALL_NUMBER
        &&InteractionSample<=TaskObjectLatchStates[ObjectIndex].AuthoredMotionStartSample
            +0.2*FramesPerSecond;
    const double ReachStepTolerance=(bGroundedObjectInteraction||bContinuousInteractionGrasp)?0.005:0.25;
    if(!Mesh||ReachErrorActor.IsNearlyZero(ReachStepTolerance))return true;
    const FName Torso=ReplayLandmark(Mesh,TEXT("reach_torso"));
    const FName LeftShoulder=ReplayLandmark(Mesh,TEXT("left_shoulder"));
    const FName RightShoulder=ReplayLandmark(Mesh,TEXT("right_shoulder"));
    const int32 TorsoIndex=Mesh->GetBoneIndex(Torso);
    const int32 LeftIndex=Mesh->GetBoneIndex(LeftShoulder);
    const int32 RightIndex=Mesh->GetBoneIndex(RightShoulder);
    USkeletalMesh* Asset=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    if(!Asset||TorsoIndex==INDEX_NONE||LeftIndex==INDEX_NONE||RightIndex==INDEX_NONE)
        return false;
    const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
    FTransform TorsoCS=Mesh->GetSocketTransform(Torso,RTS_Component);
    const FVector ShoulderMid=0.5*(
        Mesh->GetSocketTransform(LeftShoulder,RTS_Component).GetLocation()
        +Mesh->GetSocketTransform(RightShoulder,RTS_Component).GetLocation());
    const FVector ErrorComponent=Mesh->GetRelativeTransform()
        .InverseTransformVectorNoScale(ReachErrorActor).GetClampedToMaxSize(22.0);
    const FVector From=(ShoulderMid-TorsoCS.GetLocation()).GetSafeNormal();
    const FVector To=(ShoulderMid+ErrorComponent-TorsoCS.GetLocation()).GetSafeNormal();
    if(From.IsNearlyZero()||To.IsNearlyZero())return true;
    FQuat Delta=FQuat::FindBetweenNormals(From,To).GetNormalized();
    constexpr double MaxTorsoRadians=0.35;
    const double Angle=Delta.GetAngle();
    if(Angle>MaxTorsoRadians)
        Delta=FQuat::Slerp(FQuat::Identity,Delta,MaxTorsoRadians/Angle).GetNormalized();
    TorsoCS.SetRotation((Delta*TorsoCS.GetRotation()).GetNormalized());
    const int32 ParentIndex=Ref.GetParentIndex(TorsoIndex);
    const FTransform ParentCS=ParentIndex!=INDEX_NONE
        ?Mesh->GetSocketTransform(Ref.GetBoneName(ParentIndex),RTS_Component)
        :FTransform::Identity;
    FQuat CandidateLocal=TorsoCS.GetRelativeTransform(ParentCS)
        .GetRotation().GetNormalized();
    auto& Grip=GripTracks[Mesh==SourceSkeletalMesh?0:1];
    if(Grip.bTorsoAuthoredValid)
    {
        // A freely carried prop already follows the reachable hand workspace.
        // Letting the torso chase that same prop introduces a feedback loop:
        // each arm fit can pitch the trunk farther from the authored pose.
        // Transfer reach authority continuously with the existing grasp latch.
        double PropFreedom=0.0;
        if(!bGroundedObjectInteraction&&TaskObjectLatchStates.IsValidIndex(ObjectIndex))
        {
            const FTaskObjectLatchState& Latch=TaskObjectLatchStates[ObjectIndex];
            PropFreedom=CarriedBodyWeight(Latch,InteractionSample);
        }
        const double MaxTotalTorsoReachDegrees=(bPickupReach?26.0:18.0)
            *(1.0-FMath::Clamp(PropFreedom,0.0,1.0));
        const double MaxTotalTorsoReachRadians=
            FMath::DegreesToRadians(MaxTotalTorsoReachDegrees);
        const double Deviation=Grip.TorsoAuthoredLocalRotation
            .AngularDistance(CandidateLocal);
        if(Deviation>MaxTotalTorsoReachRadians)
            CandidateLocal=FQuat::Slerp(Grip.TorsoAuthoredLocalRotation,
                CandidateLocal,MaxTotalTorsoReachRadians/Deviation)
                .GetNormalized();
        // All IK iterations in this sample share ONE temporal budget. Apply it
        // to the authored-relative correction, not to world yaw or native pose.
        FQuat Correction=(CandidateLocal*Grip.TorsoAuthoredLocalRotation.Inverse()).GetNormalized();
        const double Step=Grip.PreviousTorsoCorrection.AngularDistance(Correction);
        const double MaxStep=FMath::DegreesToRadians(60.0/FMath::Max(FramesPerSecond,1.0f));
        if(Step>MaxStep&&!(bContinuousInteractionGrasp&&bInteractionFirstFrame))
            Correction=FQuat::Slerp(Grip.PreviousTorsoCorrection,Correction,MaxStep/Step).GetNormalized();
        CandidateLocal=(Correction*Grip.TorsoAuthoredLocalRotation).GetNormalized();
        Grip.TorsoReachDeviationDegrees=FMath::RadiansToDegrees(
            Grip.TorsoAuthoredLocalRotation.AngularDistance(CandidateLocal));
    }
    Mesh->BoneSpaceTransforms[TorsoIndex].SetRotation(CandidateLocal);
    Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
    return true;
}

bool AG1ReplayActor::ApplyTaskObjectRootReach(UPoseableMeshComponent* Mesh,
    const FVector& ReachErrorActor)
{
    if(bPreserveTaskAuthoredPose)return true;
    if(!Mesh)return false;
    // Navigation has already solved the embodiment stance. A hidden runtime
    // translation of the complete mesh violates that route and drags both feet.
    // Arms/torso and the airborne prop may solve contact; report infeasibility
    // rather than silently moving the character away from its planned stance.
    if(GripTracks[Mesh==SourceSkeletalMesh?0:1].bNavigationStanceAuthoritative)return true;
    // A shared horizontal residual from both hands means that the embodiment's
    // root-to-object stand-off is wrong, not that either arm needs more bending.
    // Move the virtual/root translation only; this preserves every anatomical
    // segment length and leaves the measured foot height unchanged.
    const int32 PartIndex=ObjectRoles.IndexOfByKey(Mesh==SourceSkeletalMesh
        ?TEXT("source_object"):TEXT("target_object"));
    const double BodyWeight=TaskObjectLatchStates.IsValidIndex(PartIndex)
        ?CarriedBodyWeight(TaskObjectLatchStates[PartIndex],InteractionSample):0.0;
    FVector HorizontalError=ReachErrorActor*(1.0-BodyWeight);
    HorizontalError.Z=0.0;
    HorizontalError=HorizontalError.GetClampedToMaxSize(12.0);
    if(HorizontalError.IsNearlyZero(0.25f))return true;
    // Root reach is refined several times in one frame.  Clamping each
    // iteration independently allowed twelve 12 cm corrections to accumulate
    // to roughly 144 cm, dragging both feet across the ground while the hands
    // still missed a badly placed prop. Bound total root correction from the
    // navigation-owned stance. This lets a shorter embodiment such as G1 close
    // a moderate hand/object residual, while any error beyond the reach budget
    // remains visible in the hand-contact metrics.
    const FVector NavigationLocation=
        Mesh==TargetSkeletalMesh
            ?TargetBaseRelativeLocation+TargetNavigationRootOffset
            :SourceBaseRelativeLocation+SourceNavigationRootOffset;
    constexpr double MaximumRootReachDeviationCm=35.0;
    FVector ReachDeviation=
        Mesh->GetRelativeLocation()+HorizontalError-NavigationLocation;
    ReachDeviation.Z=0.0;
    ReachDeviation=ReachDeviation.GetClampedToMaxSize(
        MaximumRootReachDeviationCm*(1.0-BodyWeight));
    FVector CorrectedLocation=NavigationLocation+ReachDeviation;
    CorrectedLocation.Z=Mesh->GetRelativeLocation().Z;
    Mesh->SetRelativeLocation(CorrectedLocation);
    return true;
}

FVector AG1ReplayActor::HeldBoxBodySeparation(UPoseableMeshComponent* Mesh,int32 I,
    const FTransform& ObjectTransform,double AllowedDepthCm) const
{
    const auto* Data=Mesh->GetSkeletalMeshRenderData();
    auto* Weights=Mesh->GetSkinWeightBuffer(0);
    if(!Data || Data->LODRenderData.IsEmpty() || !Weights)return FVector::ZeroVector;
    FTransform Box=ObjectTransform;
    Box.AddToTranslation(TaskObjectOffset);
    const FVector Centre=Box.TransformPosition(ObjectLocalCenters[I]);
    const FVector Pelvis=Mesh->GetSocketTransform(ReplayLandmark(Mesh,TEXT("pelvis")),RTS_Actor).GetLocation();
    const FVector Outward=(Centre-Pelvis).GetSafeNormal2D();
    if(Outward.IsNearlyZero())return FVector::ZeroVector;
    // Allow a small overlap before moving the carried box or the arms.
    // Use physical centimetres even when the imported prop has scale.
    const FVector Scale=Box.GetScale3D().GetAbs();
    const FVector Half=ObjectLocalHalfExtents[I]-FVector(
        AllowedDepthCm/FMath::Max(Scale.X,1.e-6),AllowedDepthCm/FMath::Max(Scale.Y,1.e-6),
        AllowedDepthCm/FMath::Max(Scale.Z,1.e-6));
    if(Half.GetMin()<=0.)return FVector::ZeroVector;
    const auto& Samples=(Mesh==SourceSkeletalMesh?SourceHandSurfaceCache:TargetHandSurfaceCache).BodySurfaceSamples;
    const FTransform ToActor=Mesh->GetComponentTransform().GetRelativeTransform(GetActorTransform());
    TArray<FMatrix44f> RefToLocal;
    Mesh->CacheRefToLocalMatrices(RefToLocal);
    TArray<FVector> Nearby;
    bool bIntersects=false;
    for(const int32 Index:Samples)
    {
        const FVector Vertex(USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,Index,
            Data->LODRenderData[0],*Weights,RefToLocal));
        const FVector Local=Box.InverseTransformPosition(ToActor.TransformPosition(Vertex))-ObjectLocalCenters[I];
        bIntersects|=(Half-Local.GetAbs()).GetMin()>0.;
        if((Half+FVector(2.*Half.GetMax())-Local.GetAbs()).GetMin()>0.)
            Nearby.Add(Local);
    }
    if(!bIntersects)return FVector::ZeroVector;
    // The intrusive surface can be a knee coming from below. Casting every
    // such vertex through the entire box along the pelvis ray can turn a
    // shallow overlap into a one-frame translation across the workspace.
    // Compare forward and upward separation on the current skinned surface.
    const FTransform& ObjectPose=ObjectTransform;
    FVector Best=FVector::ZeroVector;
    double BestCost=TNumericLimits<double>::Max();
    for(const FVector& WorldDirection:{Outward,FVector::UpVector,(Outward+FVector::UpVector).GetSafeNormal()})
    {
        const FVector Direction=Box.InverseTransformVector(WorldDirection);
        // Each vertex forbids an interval along the candidate direction. Merge
        // the overlapping intervals containing zero to find the first exit
        // without moving a nearby second surface into the box.
        TArray<FVector2D> Intervals;
        for(const FVector& Local:Nearby)
        {
            double Enter=-DBL_MAX,Exit=DBL_MAX;
            for(int32 Axis=0;Axis<3;++Axis)
            {
                if(FMath::Abs(Direction[Axis])<=1.e-6)
                {
                    if(FMath::Abs(Local[Axis])>=Half[Axis]){Enter=DBL_MAX;break;}
                    continue;
                }
                const double A=(Local[Axis]-Half[Axis])/Direction[Axis];
                const double B=(Local[Axis]+Half[Axis])/Direction[Axis];
                Enter=FMath::Max(Enter,FMath::Min(A,B));
                Exit=FMath::Min(Exit,FMath::Max(A,B));
            }
            if(Enter<Exit&&Exit>0.)Intervals.Emplace(Enter,Exit);
        }
        Intervals.Sort([](const FVector2D& A,const FVector2D& B){return A.X<B.X;});
        double Exit=0.;
        for(const FVector2D& Interval:Intervals)
        {
            if(Interval.X>Exit+1.e-3)break;
            Exit=FMath::Max(Exit,Interval.Y);
        }
        FTransform Candidate=ObjectPose;
        const FVector Offset=WorldDirection*Exit;
        Candidate.AddToTranslation(Offset);
        const double Unreachable=FVector::Distance(Candidate.GetLocation(),ProjectHeldObjectToReach(Mesh,Candidate,true));
        const double Cost=Offset.Size()+2.*Unreachable;
        if(Cost<BestCost){BestCost=Cost;Best=Offset;}
    }
    return Best;
}

bool AG1ReplayActor::ApplyTaskObjectTorsoClearance(
    UPoseableMeshComponent* Mesh,const FTransform& ObjectTransform,
    const FVector& ObjectLocalCenter,const FVector& ObjectLocalHalfExtent)
{
    if(bPreserveTaskAuthoredPose)return true;
    if(!Mesh)return false;
    auto& Grip=GripTracks[Mesh==SourceSkeletalMesh?0:1];
    const FName Pelvis=ReplayLandmark(Mesh,TEXT("pelvis"));
    const FName LeftShoulder=ReplayLandmark(Mesh,TEXT("left_shoulder"));
    const FName RightShoulder=ReplayLandmark(Mesh,TEXT("right_shoulder"));
    if(Pelvis.IsNone() || LeftShoulder.IsNone() || RightShoulder.IsNone())return false;

    FTransform EffectiveObjectTransform=ObjectTransform;
    EffectiveObjectTransform.SetLocation(
        EffectiveObjectTransform.GetLocation()+TaskObjectOffset);
    const FVector ObjectCenterActor=
        EffectiveObjectTransform.TransformPosition(ObjectLocalCenter);
    const FVector ScaledHalfExtent=
        ObjectLocalHalfExtent*EffectiveObjectTransform.GetScale3D().GetAbs();
    const FVector PelvisActor=
        Mesh->GetSocketTransform(Pelvis,RTS_Actor).GetLocation();
    const FVector ShoulderMidActor=0.5*(
        Mesh->GetSocketTransform(LeftShoulder,RTS_Actor).GetLocation()
        +Mesh->GetSocketTransform(RightShoulder,RTS_Actor).GetLocation());

    const auto PointSignedDistance=[&](const FVector& PointActor)
    {
        const FVector Local=EffectiveObjectTransform.GetRotation()
            .UnrotateVector(PointActor-ObjectCenterActor);
        const FVector Outside(
            FMath::Max(FMath::Abs(Local.X)-ScaledHalfExtent.X,0.0),
            FMath::Max(FMath::Abs(Local.Y)-ScaledHalfExtent.Y,0.0),
            FMath::Max(FMath::Abs(Local.Z)-ScaledHalfExtent.Z,0.0));
        if(!Outside.IsNearlyZero(1e-6f))return Outside.Size();
        return -FMath::Min3(
            ScaledHalfExtent.X-FMath::Abs(Local.X),
            ScaledHalfExtent.Y-FMath::Abs(Local.Y),
            ScaledHalfExtent.Z-FMath::Abs(Local.Z));
    };
    // Approximate the trunk as a capsule around the pelvis-to-shoulder axis.
    // The old point/line test ignored G1's body thickness and then translated
    // the complete mesh to satisfy it, which dragged both planted feet.  The
    // shoulder span gives a conservative radius for the torso cross-section.
    const double TorsoRadiusCm=0.5*FVector::Distance(
        Mesh->GetSocketTransform(LeftShoulder,RTS_Actor).GetLocation(),
        Mesh->GetSocketTransform(RightShoulder,RTS_Actor).GetLocation());
    const auto MeasureClearance=[&]()
    {
        double Minimum=TNumericLimits<double>::Max();
        constexpr int32 Samples=24;
        for(int32 Sample=0;Sample<=Samples;++Sample)
        {
            const double Alpha=static_cast<double>(Sample)/Samples;
            const FVector TorsoPoint=FMath::Lerp(
                Mesh->GetSocketTransform(Pelvis,RTS_Actor).GetLocation(),
                0.5*(Mesh->GetSocketTransform(LeftShoulder,RTS_Actor).GetLocation()
                    +Mesh->GetSocketTransform(RightShoulder,RTS_Actor).GetLocation()),
                Alpha);
            Minimum=FMath::Min(Minimum,PointSignedDistance(TorsoPoint));
        }
        return Minimum-TorsoRadiusCm;
    };

    const int32 PartIndex=ObjectRoles.IndexOfByKey(Mesh==SourceSkeletalMesh
        ?TEXT("source_object"):TEXT("target_object"));
    const double MinimumClearanceCm=8.0*(1.0-(TaskObjectLatchStates.IsValidIndex(PartIndex)
        ?CarriedBodyWeight(TaskObjectLatchStates[PartIndex],InteractionSample):0.0));
    Grip.TorsoObjectClearanceCm=MeasureClearance();
    if(Grip.TorsoObjectClearanceCm>=MinimumClearanceCm)return true;

    FVector AwayActor=ShoulderMidActor-ObjectCenterActor;
    AwayActor.Z=0.0;
    AwayActor=AwayActor.GetSafeNormal();
    if(AwayActor.IsNearlyZero())
    {
        AwayActor=-EffectiveObjectTransform.GetRotation().GetForwardVector();
        AwayActor.Z=0.0;
        AwayActor=AwayActor.GetSafeNormal();
    }
    if(AwayActor.IsNearlyZero())return true;

    // Preserve the navigation root and planted feet.  Try leaning only the
    // upper torso away from the box; ApplyTaskObjectTorsoReach clamps the
    // accumulated change to the existing 12-degree authored-pose budget.
    constexpr int32 MaxClearanceIterations=6;
    for(int32 Iteration=0;Iteration<MaxClearanceIterations;++Iteration)
    {
        const double PreviousClearance=Grip.TorsoObjectClearanceCm;
        if(!ApplyTaskObjectTorsoReach(Mesh,AwayActor*22.0))return false;
        Grip.TorsoObjectClearanceCm=MeasureClearance();
        if(Grip.TorsoObjectClearanceCm>=MinimumClearanceCm
            ||Grip.TorsoObjectClearanceCm<=PreviousClearance+0.05)break;
    }

    return true;
}

FString AG1ReplayActor::ReadReplayWorldTransforms(
    UPoseableMeshComponent* DrivenMesh, const TArray<FName>& BoneNames, const FString& ObjectRole) const
{
    if (!IsValid(DrivenMesh) || !DrivenMesh->GetSkinnedAsset() || BoneNames.IsEmpty() || ObjectRole.IsEmpty())
        return {};
    const int32 Index = ObjectRoles.IndexOfByKey(ObjectRole);
    if (!ObjectParts.IsValidIndex(Index) || !IsValid(ObjectParts[Index]))
        return {};

    TArray<double> Values;
    Values.Reserve((BoneNames.Num() + 1) * 10);
    const auto Append = [&Values](const FTransform& Transform)
    {
        const FVector P = Transform.GetLocation(), S = Transform.GetScale3D();
        const FQuat Q = Transform.GetRotation();
        Values.Append({P.X, P.Y, P.Z, Q.X, Q.Y, Q.Z, Q.W, S.X, S.Y, S.Z});
    };
    for (const FName Name : BoneNames)
    {
        if (DrivenMesh->GetBoneIndex(Name) == INDEX_NONE)
            return {};
        Append(DrivenMesh->GetBoneTransformByName(Name, EBoneSpaces::WorldSpace));
    }
    Append(ObjectParts[Index]->GetComponentTransform());
    return FBase64::Encode(reinterpret_cast<const uint8*>(Values.GetData()), Values.Num() * sizeof(double));
}

FString AG1ReplayActor::GetReplaySkeletonDebugJson() const
{
    auto Json=MakeShared<FJsonObject>();
    auto Tracks=MakeShared<FJsonObject>();
    Json->SetStringField(TEXT("units"),TEXT("world centimetres; XYZW quaternion; scale"));
    const auto Pose=[](const FTransform& T) {
        TArray<TSharedPtr<FJsonValue>> A;
        const FVector P=T.GetLocation(),S=T.GetScale3D();const FQuat Q=T.GetRotation();
        for(double V:{P.X,P.Y,P.Z,Q.X,Q.Y,Q.Z,Q.W,S.X,S.Y,S.Z})A.Add(MakeShared<FJsonValueNumber>(V));
        return MakeShared<FJsonValueArray>(A);
    };
    for(int32 Rig=0;Rig<2;++Rig)
    {
        UPoseableMeshComponent* Mesh=Rig?TargetSkeletalMesh:SourceSkeletalMesh;
        if(!Mesh||!Mesh->GetSkinnedAsset())continue;
        const auto& Ref=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton();
        auto Skeleton=MakeShared<FJsonObject>();
        TArray<TSharedPtr<FJsonValue>> Names,Parents,World,Local;
        for(int32 Bone=0;Bone<Ref.GetNum();++Bone)
        {
            Names.Add(MakeShared<FJsonValueString>(Ref.GetBoneName(Bone).ToString()));
            Parents.Add(MakeShared<FJsonValueNumber>(Ref.GetParentIndex(Bone)));
            World.Add(Pose(Mesh->GetSocketTransform(Ref.GetBoneName(Bone),RTS_World)));
            Local.Add(Pose(Mesh->BoneSpaceTransforms[Bone]));
        }
        Skeleton->SetArrayField(TEXT("names"),Names);Skeleton->SetArrayField(TEXT("parents"),Parents);
        Skeleton->SetArrayField(TEXT("world"),World);Skeleton->SetArrayField(TEXT("local"),Local);
        Skeleton->SetField(TEXT("component_world"),Pose(Mesh->GetComponentTransform()));
        const FString& Identity=TrackIdentities[Rig];
        Skeleton->SetStringField(TEXT("embodiment"),Identity);
        Tracks->SetObjectField(Rig ? TEXT("target") : TEXT("source"),Skeleton);
        // Existing diagnostic readers index these two historical identities directly.
        if(Identity==TEXT("smplx") || Identity==TEXT("g1"))
            Json->SetObjectField(Identity,Skeleton);
    }
    Json->SetObjectField(TEXT("tracks"),Tracks);
    auto Props=MakeShared<FJsonObject>();
    for(int32 I=0;I<ObjectParts.Num();++I)if(ObjectParts[I]&&ObjectRoles.IsValidIndex(I))
        Props->SetField(ObjectRoles[I],Pose(ObjectParts[I]->GetComponentTransform()));
    Json->SetObjectField(TEXT("objects"),Props);
    FString Out;FJsonSerializer::Serialize(Json,TJsonWriterFactory<>::Create(&Out));return Out;
}

FString AG1ReplayActor::SampleNativeSkeletonDebugJson(float FrameA,float FrameB,float BlendAlpha)
{
    if(!FMath::IsFinite(FrameA)||!FMath::IsFinite(FrameB)||!FMath::IsFinite(BlendAlpha)
        ||FrameA<0.f||FrameB<0.f||FrameA>Frames-1||FrameB>Frames-1||BlendAlpha<0.f||BlendAlpha>1.f
        ||!SourceAnimation||!TargetAnimation)return TEXT("{\"error\":\"Invalid native debug sample\"}");
    if(!UpdatePoseBlend(SourceSkeletalMesh,SourceSamplerA,SourceSamplerB,SourceAnimation,FrameA,FrameB,BlendAlpha)
        ||!UpdatePoseBlend(TargetSkeletalMesh,TargetSamplerA,TargetSamplerB,TargetAnimation,FrameA,FrameB,BlendAlpha))
        return TEXT("{\"error\":\"Cannot sample imported debug tracks\"}");
    SourceSkeletalMesh->SetRelativeLocation(SourceBaseRelativeLocation);
    TargetSkeletalMesh->SetRelativeLocation(TargetBaseRelativeLocation);
    // Prop fields remain unchanged; use the exported reference object track
    // for this native-only sample. This method never represents task execution.
    return GetReplaySkeletonDebugJson();
}

FString AG1ReplayActor::SampleNativeTargetArmGeometry(float Frame)
{
    TSharedRef<FJsonObject> Result=MakeShared<FJsonObject>();
    if(!FMath::IsFinite(Frame)||Frame<0.0f||Frame>Frames-1||!TargetAnimation
        ||!UpdatePoseBlend(TargetSkeletalMesh,TargetSamplerA,TargetSamplerB,
            TargetAnimation,Frame,Frame,0.0f)
        ||!UpdatePoseBlend(SourceSkeletalMesh,SourceSamplerA,SourceSamplerB,
            SourceAnimation,Frame,Frame,0.0f))
        Result->SetStringField(TEXT("error"),TEXT("Cannot sample native target arm geometry"));
    else
    {
        // Use a dedicated preflight actor. No hand state, task offsets, torso
        // refinement or grounding may contaminate the authored reach geometry.
        TargetSkeletalMesh->SetRelativeLocation(TargetBaseRelativeLocation);
        SourceSkeletalMesh->SetRelativeLocation(SourceBaseRelativeLocation);
        for (bool bSource : {true, false})
        {
            UPoseableMeshComponent* Mesh = bSource ? SourceSkeletalMesh : TargetSkeletalMesh;
            const FString Prefix = bSource ? TEXT("source_") : TEXT("target_");
            const auto AddJoint = [&](const FString& Key, FName Bone)
            {
                if (Bone.IsNone())
                {
                    Result->SetStringField(TEXT("error"), TEXT("Missing arm geometry landmark: ") + Key);
                    return;
                }
                const FTransform T = Mesh->GetSocketTransform(Bone, RTS_World);
                const FVector P = T.GetLocation();
                const FQuat Q = T.GetRotation();
                TArray<TSharedPtr<FJsonValue>> Values;
                for (double V : {P.X,P.Y,P.Z,Q.X,Q.Y,Q.Z,Q.W}) Values.Add(MakeShared<FJsonValueNumber>(V));
                Result->SetArrayField(Key, Values);
            };
            AddJoint(Prefix + TEXT("pelvis"), ReplayLandmark(Mesh, TEXT("pelvis")));
            for (bool bLeft : {true, false})
            {
                const FReplayArmLandmarks Arm(Mesh, bLeft);
                const FString Side = Prefix + (bLeft ? TEXT("left_") : TEXT("right_"));
                AddJoint(Side + TEXT("shoulder"), Arm.Base);
                AddJoint(Side + TEXT("ik_shoulder"), Arm.Shoulder);
                AddJoint(Side + TEXT("elbow"), Arm.Elbow);
                AddJoint(Side + TEXT("wrist"), Arm.Wrist);
            }
        }
        for(const bool bLeft:{true,false})
        {
            const FString Side=bLeft?TEXT("left"):TEXT("right");
            for(const bool bSource:{true,false})
            {
                FQuat Q;
                if(!SemanticPalmFrame(bSource?SourceSkeletalMesh:TargetSkeletalMesh,bLeft,Q))
                {
                    Result->SetStringField(TEXT("error"),TEXT("Missing semantic palm frame"));
                    continue;
                }
                TArray<TSharedPtr<FJsonValue>> Values;
                for(double V:{Q.X,Q.Y,Q.Z,Q.W})Values.Add(MakeShared<FJsonValueNumber>(V));
                Result->SetArrayField((bSource?TEXT("source_"):TEXT("target_"))+Side+TEXT("_palm_rotation"),Values);
            }
        }
    }
    FString Out; FJsonSerializer::Serialize(Result,TJsonWriterFactory<>::Create(&Out)); return Out;
}

FString AG1ReplayActor::SampleNativeInteractionArmGeometry(float Frame)
{
    TSharedPtr<FJsonObject> Result;
    const FString Native=SampleNativeTargetArmGeometry(Frame);
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Native),Result)||!Result.IsValid())return Native;
    const bool bGroundedGrip=bGroundedObjectInteraction&&bHandDrivenObject;
    if(!bContinuousInteractionGrasp&&!bGroundedGrip)
        Result->SetStringField(TEXT("error"),TEXT("Material stance sampling requires an active task contact policy"));
    else if(!Result->HasField(TEXT("error")))
    {
        // A dedicated preflight actor first captures the runtime grasp once.
        // Native pose sampling above then removes all IK while retaining its
        // material vertex and object anchor identities. No wrist proxy or
        // semantic palm remapping is introduced by the planner.
        const bool bSource=SourceSkeletalMesh->IsVisible();
        UPoseableMeshComponent* Mesh=bSource?SourceSkeletalMesh:TargetSkeletalMesh;
        const FString Prefix=bSource?TEXT("source"):TEXT("target");
        FTransform GroundedObject;
        if(bGroundedGrip)
        {
            const int32 Part=ObjectRoles.IndexOfByKey(Prefix+TEXT("_object"));
            if(!ObjectTransformIndices.IsValidIndex(Part)||!UpdateGraspReference(Frame,Frame,0.f))
                return TEXT("{\"error\":\"Cannot sample grounded task grasp reference\"}");
            GroundedObject=SamplePackedTransform(TargetBytes,Frames,ManifestPartCount,
                ObjectTransformIndices[Part],Frame);
            GroundedObject.AddToTranslation(TargetOffset);
        }
        if(!RefreshHandSurfaceVertices(Mesh,true))
            Result->SetStringField(TEXT("error"),TEXT("Cannot sample material hand geometry"));
        else for(const bool bLeft:{true,false})
        {
            const FHandContactState& Hand=bSource?(bLeft?GripTracks[0].LeftHandState:GripTracks[0].RightHandState)
                :(bLeft?GripTracks[1].LeftHandState:GripTracks[1].RightHandState);
            if(!Hand.bHasObjectAnchor||!Hand.bHasSurfaceVertex)continue;
            FVector Contact;
            if(!GetHandSurfaceVertexActorPosition(Mesh,Hand.SurfaceVertexIndex,Contact))
            {Result->SetStringField(TEXT("error"),TEXT("Cannot read captured material vertex"));break;}
            const FString Side=bLeft?TEXT("left"):TEXT("right");
            const FName Wrist=ReplayLandmark(Mesh,HumanoidRig::SidedRole(bLeft,TEXT("wrist")));
            const FTransform W=Mesh->GetSocketTransform(Wrist,RTS_Actor);
            const FVector Lever=W.GetRotation().UnrotateVector(Contact-W.GetLocation());
            TSharedRef<FJsonObject> Geometry=MakeShared<FJsonObject>();
            Geometry->SetNumberField(TEXT("vertex_index"),Hand.SurfaceVertexIndex);
            const auto Add=[&](const TCHAR* Name,const FVector& P)
            {
                TArray<TSharedPtr<FJsonValue>> Values;
                for(double V:{P.X,P.Y,P.Z})Values.Add(MakeShared<FJsonValueNumber>(V));
                Geometry->SetArrayField(Name,Values);
            };
            Add(TEXT("object_anchor_local"),Hand.ObjectAnchorLocal);
            Add(TEXT("wrist_to_material_local_cm"),Lever);
            Add(TEXT("native_material_actor_cm"),Contact);
            if(bGroundedGrip)
            {
                const FQuat WristRotation=GetGroundedWristRotation(Mesh,bLeft,GroundedObject.GetRotation());
                Add(TEXT("grounded_wrist_actor_cm"),GroundedObject.TransformPosition(Hand.ObjectAnchorLocal)
                    -WristRotation.RotateVector(Hand.WristToContactLocal));
            }
            Result->SetObjectField(Prefix+TEXT("_")+Side+TEXT("_material_grasp"),Geometry);
        }
    }
    FString Out;FJsonSerializer::Serialize(Result.ToSharedRef(),TJsonWriterFactory<>::Create(&Out));return Out;
}

namespace
{
struct FReplayHingeBones
{
    FName Proximal, Hinge, Distal;
};

FReplayHingeBones ResolveReplayHinge(UPoseableMeshComponent* Mesh,int32 Index)
{
    const bool bLeft=Index%2==0;
    if(Index<2)
    {
        const FReplayArmLandmarks Arm(Mesh,bLeft);
        return {Arm.Shoulder,Arm.Elbow,Arm.Wrist};
    }
    const auto* Asset=CastChecked<USkeletalMesh>(Mesh->GetSkinnedAsset());
    const auto Leg=HumanoidRig::ResolveLeg(*Asset,bLeft);
    return {Leg.Hip,Leg.Knee,Leg.Ankle};
}

struct FReplayHingeSample
{
    FTransform Joint, Parent;
    FVector Upper, Lower, Flex;
    double SignedDegrees=0.;

    bool Read(UPoseableMeshComponent* Mesh,const FReplayHingeBones& Chain,const FVector& AxisInParent)
    {
        if(AxisInParent.IsNearlyZero())return false;
        Joint=Mesh->GetSocketTransform(Chain.Hinge,RTS_Component);
        Parent=Mesh->GetSocketTransform(Mesh->GetParentBone(Chain.Hinge),RTS_Component);
        Upper=(Joint.GetLocation()-Mesh->GetSocketTransform(Chain.Proximal,RTS_Component).GetLocation()).GetSafeNormal();
        Lower=(Mesh->GetSocketTransform(Chain.Distal,RTS_Component).GetLocation()-Joint.GetLocation()).GetSafeNormal();
        Flex=FVector::CrossProduct(Parent.TransformVectorNoScale(AxisInParent),Upper).GetSafeNormal();
        if(Flex.IsNearlyZero()||Lower.IsNearlyZero())return false;
        const double Angle=FMath::RadiansToDegrees(FMath::Acos(
            FMath::Clamp(FVector::DotProduct(Upper,Lower),-1.,1.)));
        SignedDegrees=FVector::DotProduct(Flex,Lower)<0. ? -Angle : Angle;
        return true;
    }
};
}

void AG1ReplayActor::CalibrateReplayHinges(UPoseableMeshComponent* Mesh,UAnimSequence* Animation,int32 Track)
{
    const auto* Asset=CastChecked<USkeletalMesh>(Mesh->GetSkinnedAsset());
    FReplayRobotJointProfile MechanicalLegs;
    const bool bHasMechanicalLegs=MechanicalLegs.Initialize(Mesh);
    FReplayRobotBodyIK Mechanical;
    const bool bHasMechanicalProfile=Mechanical.Initialize(Mesh);
    const auto& Skeleton=Asset->GetRefSkeleton();
    const auto RestComponent=[&](FName Name) {
        int32 I=Skeleton.FindBoneIndex(Name);
        FTransform T=Skeleton.GetRefBonePose()[I];
        while((I=Skeleton.GetParentIndex(I))!=INDEX_NONE)T=T*Skeleton.GetRefBonePose()[I];
        return T;
    };
    const UHumanoidRig* Profile=nullptr;
    if(const auto* UserData=Asset->GetAssetUserDataArray())
        for(const UAssetUserData* Entry:*UserData)
            if((Profile=Cast<UHumanoidRig>(Entry)))break;
    for(int32 JointIndex=0;JointIndex<4;++JointIndex)
    {
        const FReplayHingeBones Chain=ResolveReplayHinge(Mesh,JointIndex);
        const bool bKnee=JointIndex>=2;
        auto& Limit=GripTracks[Track].HingeLimits[JointIndex];
        Limit=FReplayHingeLimit();
        if(bKnee)Limit.MaximumDegrees=145.;
        if(Chain.Proximal.IsNone()||Chain.Hinge.IsNone()||Chain.Distal.IsNone())continue;
        const FName Parent=Mesh->GetParentBone(Chain.Hinge);
        if(Parent.IsNone())continue;
        const FName HingeRole=HumanoidRig::SidedRole(JointIndex%2==0,bKnee?TEXT("knee"):TEXT("elbow"));
        if(Profile)
        {
            if(const FVector2D* Bounds=Profile->HingeFlexionDegrees.Find(HingeRole);
                Bounds&&!Bounds->ContainsNaN()&&Bounds->X>=0.&&Bounds->X<=Bounds->Y&&Bounds->Y<180.)
            {
                Limit.MinimumDegrees=Bounds->X;
                Limit.MaximumDegrees=Bounds->Y;
            }
            if(const FVector* Axis=Profile->HingeFlexionAxes.Find(HingeRole);Axis&&!Axis->ContainsNaN())
                Limit.AxisInParent=Axis->GetSafeNormal();
        }
        if(bKnee?bHasMechanicalLegs:bHasMechanicalProfile)
        {
            const int32 Bone=Mesh->GetBoneIndex(Chain.Hinge);
            const auto IsHinge=[Bone](const auto& Native){return Native.Bone==Bone;};
            const auto* Joint=bKnee
                ?Algo::FindByPredicate(MechanicalLegs.Joints[JointIndex%2],IsHinge)
                :Algo::FindByPredicate(Mechanical.Chains[JointIndex%2+2].Joints,IsHinge);
            if(Joint)
            {
                const FTransform Rest=RestComponent(Chain.Hinge);
                const FVector Axis=Rest.TransformVectorNoScale(Joint->Axis);
                const FVector Upper=FVector::VectorPlaneProject(Rest.GetLocation()-RestComponent(Chain.Proximal).GetLocation(),Axis).GetSafeNormal();
                const FVector Lower=FVector::VectorPlaneProject(RestComponent(Chain.Distal).GetLocation()-Rest.GetLocation(),Axis).GetSafeNormal();
                if(!Upper.IsNearlyZero()&&!Lower.IsNearlyZero())
                {
                    const double RestAngle=FMath::RadiansToDegrees(FMath::Atan2(
                        FVector::DotProduct(Axis,FVector::CrossProduct(Upper,Lower)),FVector::DotProduct(Upper,Lower)));
                    const FVector BendDirection=(bKnee?-1.:1.)*HumanoidRig::ResolveForward(*Asset);
                    const double PositiveTravel=FMath::RadiansToDegrees(Joint->Max)+RestAngle;
                    const double NegativeTravel=-FMath::RadiansToDegrees(Joint->Min)-RestAngle;
                    const double FlexEvidence=PositiveTravel>2.*FMath::Max(1.,NegativeTravel)?1.:
                        NegativeTravel>2.*FMath::Max(1.,PositiveTravel)?-1.:
                        FMath::Abs(RestAngle)>=20.?RestAngle:
                        FVector::DotProduct(FVector::CrossProduct(Axis,Upper),BendDirection);
                    const double Sign=FlexEvidence<0.?-1.:1.;
                    Limit.NativeStraightDegrees=-RestAngle;
                    Limit.NativeFlexionSign=Sign;
                    const double Min=(FMath::RadiansToDegrees(Joint->Min)+RestAngle)*Sign;
                    const double Max=(FMath::RadiansToDegrees(Joint->Max)+RestAngle)*Sign;
                    const double LowerBound=FMath::Max(Limit.MinimumDegrees,FMath::Min(Min,Max));
                    const double UpperBound=FMath::Min(Limit.MaximumDegrees,FMath::Max(Min,Max));
                    if(LowerBound<UpperBound)
                    {
                        Limit.MinimumDegrees=LowerBound;
                        Limit.MaximumDegrees=UpperBound;
                        if(bKnee)
                        {
                            Limit.Native=*Joint;
                        }
                        else if(Limit.AxisInParent.IsNearlyZero())
                        {
                            Limit.AxisInParent=RestComponent(Parent).InverseTransformVectorNoScale(Axis)*Sign;
                        }
                        continue;
                    }
                }
            }
        }
        if(!Limit.AxisInParent.IsNearlyZero())continue;

        // Calibrate the positive flexion axis from well-bent authored poses.
        // The joint parent frame removes shoulder/hip rotation and scene heading.
        FVector AxisEvidence=FVector::ZeroVector;
        for(int32 Index=0;Index<=24;++Index)
        {
            const double Time=Animation->GetPlayLength()*Index/24.;
            FTransform S,E,W,P;
            if(!HumanoidRig::SampleBoneComponent(*Animation,Chain.Proximal,Time,S)
                ||!HumanoidRig::SampleBoneComponent(*Animation,Chain.Hinge,Time,E)
                ||!HumanoidRig::SampleBoneComponent(*Animation,Chain.Distal,Time,W)
                ||!HumanoidRig::SampleBoneComponent(*Animation,Parent,Time,P))continue;
            const FVector Upper=(E.GetLocation()-S.GetLocation()).GetSafeNormal();
            const FVector Lower=(W.GetLocation()-E.GetLocation()).GetSafeNormal();
            const FVector Bend=FVector::CrossProduct(Upper,Lower);
            const double Confidence=FMath::Max(0.,Bend.Size()-.25);
            AxisEvidence+=P.InverseTransformVectorNoScale(Bend)*Confidence;
        }
        Limit.AxisInParent=AxisEvidence.GetSafeNormal();
        if(Limit.AxisInParent.IsNearlyZero())
        {
            FTransform S,E,P;
            if(HumanoidRig::SampleBoneComponent(*Animation,Chain.Proximal,0.,S)
                &&HumanoidRig::SampleBoneComponent(*Animation,Chain.Hinge,0.,E)
                &&HumanoidRig::SampleBoneComponent(*Animation,Parent,0.,P))
            {
                const FVector Upper=(E.GetLocation()-S.GetLocation()).GetSafeNormal();
                FVector Axis=FVector::CrossProduct(Upper,(bKnee?-1.:1.)*HumanoidRig::ResolveForward(*Asset));
                if(Axis.IsNearlyZero())Axis=FVector::CrossProduct(Upper,-FVector::UpVector);
                Limit.AxisInParent=P.InverseTransformVectorNoScale(Axis).GetSafeNormal();
            }
        }
    }
}

FVector2D AG1ReplayActor::FReplayHingeLimit::FrameRange(double Fps) const
{
    const double MaxStep=240./FMath::Max(1.,Fps);
    return PreviousFlexion.IsSet()?FVector2D(
        FMath::Max(MinimumDegrees,PreviousFlexion.GetValue()-MaxStep),
        FMath::Min(MaximumDegrees,PreviousFlexion.GetValue()+MaxStep)):
        FVector2D(MinimumDegrees,MaximumDegrees);
}

FVector2D AG1ReplayActor::FReplayHingeLimit::NativeRangeRadians(double Fps) const
{
    const FVector2D Flexion=FrameRange(Fps)*NativeFlexionSign+FVector2D(NativeStraightDegrees,NativeStraightDegrees);
    return {FMath::DegreesToRadians(FMath::Min(Flexion.X,Flexion.Y)),
            FMath::DegreesToRadians(FMath::Max(Flexion.X,Flexion.Y))};
}

double AG1ReplayActor::FReplayHingeLimit::ReadNativeFlexion(const UPoseableMeshComponent* Mesh) const
{
    const auto& Joint=Native.GetValue();
    const FQuat Delta=(Joint.Rest.Inverse()*Mesh->BoneSpaceTransforms[Joint.Bone].GetRotation()).GetNormalized();
    const double Angle=FMath::RadiansToDegrees(FMath::UnwindRadians(2.*FMath::Atan2(
        FVector::DotProduct(FVector(Delta.X,Delta.Y,Delta.Z),Joint.Axis),Delta.W)));
    return NativeFlexionSign*(Angle-NativeStraightDegrees);
}

void AG1ReplayActor::UpdateReplayHingeHistory(UPoseableMeshComponent* Mesh,bool bReset)
{
    auto& Grip=GripTracks[Mesh==SourceSkeletalMesh?0:1];
    for(int32 Index=0;Index<4;++Index)
    {
        auto& Limit=Grip.HingeLimits[Index];
        Limit.PreviousFlexion.Reset();
        if(bReset)continue;
        FReplayHingeSample Sample;
        if(Limit.Native.IsSet())
            Limit.PreviousFlexion=FMath::Clamp(Limit.ReadNativeFlexion(Mesh),Limit.MinimumDegrees,Limit.MaximumDegrees);
        else if(Sample.Read(Mesh,ResolveReplayHinge(Mesh,Index),Limit.AxisInParent))
            Limit.PreviousFlexion=FMath::Clamp(Sample.SignedDegrees,Limit.MinimumDegrees,Limit.MaximumDegrees);
    }
}

void AG1ReplayActor::ClampReplayHinges(UPoseableMeshComponent* Mesh, int32 OnlyHinge)
{
    const auto& Grip=GripTracks[Mesh==SourceSkeletalMesh?0:1];
    for(int32 Index=0;Index<4;++Index)
    {
        // Palm IK constrains one elbow without changing the other arm or the legs.
        if (OnlyHinge != INDEX_NONE && Index != OnlyHinge) continue;
        const auto& Limit=Grip.HingeLimits[Index];
        const FVector2D Range=Limit.FrameRange(FramesPerSecond);
        if(Limit.Native.IsSet())
        {
            const double Flexion=Limit.ReadNativeFlexion(Mesh);
            const double Limited=FMath::Clamp(Flexion,Range.X,Range.Y);
            if(FMath::IsNearlyEqual(Flexion,Limited,.005))continue;
            const auto& Joint=Limit.Native.GetValue();
            const double Radians=FMath::DegreesToRadians(Limited*Limit.NativeFlexionSign+Limit.NativeStraightDegrees);
            Mesh->BoneSpaceTransforms[Joint.Bone].SetRotation((Joint.Rest*FQuat(Joint.Axis,Radians)).GetNormalized());
            Mesh->MarkRefreshTransformDirty();
            Mesh->RefreshBoneTransforms();
            continue;
        }
        const FReplayHingeBones Chain=ResolveReplayHinge(Mesh,Index);
        FReplayHingeSample Sample;
        if(!Sample.Read(Mesh,Chain,Limit.AxisInParent))continue;
        const double Limited=FMath::Clamp(Sample.SignedDegrees,Range.X,Range.Y);
        if(FMath::IsNearlyEqual(Sample.SignedDegrees,Limited,.005))continue;
        const double Radians=FMath::DegreesToRadians(Limited);
        const FVector Direction=Sample.Upper*FMath::Cos(Radians)+Sample.Flex*FMath::Sin(Radians);
        const FQuat Rotation=FQuat::FindBetweenNormals(Sample.Lower,Direction)*Sample.Joint.GetRotation();
        Mesh->BoneSpaceTransforms[Mesh->GetBoneIndex(Chain.Hinge)].SetRotation(
            (Sample.Parent.GetRotation().Inverse()*Rotation).GetNormalized());
        Mesh->MarkRefreshTransformDirty();
        Mesh->RefreshBoneTransforms();
    }
}

bool AG1ReplayActor::SetReplayBlend(float FrameA,float FrameB,float BlendAlpha)
{
    bObjectRelativePoseApplied=false;
    if(!FMath::IsFinite(FrameA)||!FMath::IsFinite(FrameB)||!FMath::IsFinite(BlendAlpha)
        ||FrameA<0.0f||FrameA>Frames-1||FrameB<0.0f||FrameB>Frames-1
        ||BlendAlpha<0.0f||BlendAlpha>1.0f||!SourceAnimation||!TargetAnimation)
        return Fail(TEXT("Replay blend sample out of range or unloaded"));
    bInteractionFirstFrame=CurrentSampleA<0.0f||(FrameA==0.0f&&FrameB<=1.0f);
    if(bHandDrivenObject||bGroundedObjectInteraction||bContinuousInteractionGrasp)
    {
        UpdateReplayHingeHistory(SourceSkeletalMesh,bInteractionFirstFrame);
        UpdateReplayHingeHistory(TargetSkeletalMesh,bInteractionFirstFrame);
    }
    InteractionSample=FMath::Lerp(static_cast<double>(FrameA),static_cast<double>(FrameB),static_cast<double>(BlendAlpha));
    if(bHandDrivenObject&&!bGroundedObjectInteraction&&!bContinuousInteractionGrasp)
    {
        // Acquire body ownership from the last final pose, before new wrist
        // targets or grounding can independently move the object.
        for(int32 I=0;I<ObjectParts.Num();++I)
        {
            FTaskObjectLatchState& Latch=TaskObjectLatchStates[I];
            if(Latch.CarryOffsetFromBody.IsSet())continue;
            Latch.DisplayedCarryAnchor.Reset();
            if(bInteractionFirstFrame||!Latch.bWasHandDriven||Latch.TemporalGripAlpha<0.95)continue;
            const bool bSource=ObjectRoles[I].Equals(TEXT("source_object"),ESearchCase::IgnoreCase);
            if(!bSource&&!ObjectRoles[I].Equals(TEXT("target_object"),ESearchCase::IgnoreCase))continue;
            FVector Body;
            if(!ReadCarryingBody(bSource?SourceSkeletalMesh:TargetSkeletalMesh,Body))continue;
            const FTransform& Prior=ObjectParts[I]->GetRelativeTransform();
            Latch.DisplayedCarryAnchor=FTransform(Prior.GetRotation(),Prior.GetLocation()-Body);
        }
    }
    if(bHandDrivenObject&&!bContinuousInteractionGrasp&&!bInteractionFirstFrame)
    {
        // Capture the displayed arm after the last frame's post-grounding
        // solve. Every solve in this frame uses the same branch reference.
        for(int32 Track=0;Track<2;++Track)
        {
            auto* Mesh=Track==0?SourceSkeletalMesh:TargetSkeletalMesh;
            if(!Mesh->IsVisible())continue;
            auto& Prior=InteractionPreviousFinalComponentPose[Track];
            Prior.SetNum(Mesh->BoneSpaceTransforms.Num());
            for(const bool bLeft:{true,false})
            {
                const FReplayArmLandmarks Arm(Mesh,bLeft);
                const FName Shoulder=bGroundedObjectInteraction?Arm.Base:Arm.Shoulder;
                for(const FName Bone:{Shoulder,Arm.Elbow,Arm.Wrist})
                {
                    const int32 Index=Mesh->GetBoneIndex(Bone);
                    if(Prior.IsValidIndex(Index))Prior[Index]=Mesh->GetSocketTransform(Bone,RTS_Component);
                }
            }
        }
    }
    // Read the previous FINAL torso pose (including post-grounding IK) before
    // replacing it. A source-loop wrap is still a consecutive rendered frame.
    const int32 PreviousTorsoIndex=TargetSkeletalMesh->GetBoneIndex(ReplayLandmark(TargetSkeletalMesh,TEXT("reach_torso")));
    const int32 PreviousSourceSpine=SourceSkeletalMesh->GetBoneIndex(ReplayLandmark(SourceSkeletalMesh,TEXT("reach_torso")));
    GripTracks[0].PreviousTorsoCorrection=GripTracks[0].bTorsoAuthoredValid
        &&SourceSkeletalMesh->BoneSpaceTransforms.IsValidIndex(PreviousSourceSpine)
        ?(SourceSkeletalMesh->BoneSpaceTransforms[PreviousSourceSpine].GetRotation()
            *GripTracks[0].TorsoAuthoredLocalRotation.Inverse()).GetNormalized()
        :FQuat::Identity;
    GripTracks[1].PreviousTorsoCorrection=GripTracks[1].bTorsoAuthoredValid
        &&TargetSkeletalMesh->BoneSpaceTransforms.IsValidIndex(PreviousTorsoIndex)
        ?(TargetSkeletalMesh->BoneSpaceTransforms[PreviousTorsoIndex].GetRotation()
            *GripTracks[1].TorsoAuthoredLocalRotation.Inverse()).GetNormalized()
        :FQuat::Identity;
    // Start each sample from the authored pose. The stable object-space hand
    // anchors are reused, while IK follows the displayed prop transform.
    SourceSkeletalMesh->SetRelativeLocation(
        SourceBaseRelativeLocation+SourceNavigationRootOffset);
    TargetSkeletalMesh->SetRelativeLocation(
        TargetBaseRelativeLocation+TargetNavigationRootOffset);
    if(!UpdatePoseBlend(SourceSkeletalMesh,SourceSamplerA,SourceSamplerB,SourceAnimation,FrameA,FrameB,BlendAlpha)
        ||!UpdatePoseBlend(TargetSkeletalMesh,TargetSamplerA,TargetSamplerB,TargetAnimation,FrameA,FrameB,BlendAlpha))
        return Fail(TEXT("Replay pose blend bone layout mismatch"));
    if(!ApplyLowerBodyLocomotion(0))
        return Fail(TEXT("Cannot apply source lower-body locomotion overlay"));
    if(!ApplyLowerBodyLocomotion(1))
        return Fail(TEXT("Cannot apply target lower-body locomotion overlay"));
    for (int32 Track=0; Track<2; ++Track)
    {
        bHasCarryAuthoredAnkles[Track]=false;
        auto* Mesh=Track==0 ? SourceSkeletalMesh : TargetSkeletalMesh;
        if (!Mesh->IsVisible() || !bHandDrivenObject || bContinuousInteractionGrasp)
            continue;
        const FName Left=ResolveReplayHinge(Mesh,2).Distal;
        const FName Right=ResolveReplayHinge(Mesh,3).Distal;
        if (Mesh->GetBoneIndex(Left)==INDEX_NONE || Mesh->GetBoneIndex(Right)==INDEX_NONE)
            continue;
        // Grounding needs the clip's target, independent of the previous
        // displayed frame that bounds the actual knee solve below.
        CarryAuthoredAnkles[Track][0]=Mesh->GetSocketLocation(Left);
        CarryAuthoredAnkles[Track][1]=Mesh->GetSocketLocation(Right);
        bHasCarryAuthoredAnkles[Track]=true;
    }
    if(bHandDrivenObject||bGroundedObjectInteraction||bContinuousInteractionGrasp)
    {
        ClampReplayHinges(SourceSkeletalMesh);
        ClampReplayHinges(TargetSkeletalMesh);
    }
    if(bContinuousInteractionGrasp)
    {
        for(int32 Rig=0;Rig<2;++Rig)
        {
            UPoseableMeshComponent* Mesh=Rig==0?SourceSkeletalMesh:TargetSkeletalMesh;
            InteractionAuthoredLocalPose[Rig]=Mesh->BoneSpaceTransforms;
            auto& ComponentPose=InteractionAuthoredComponentPose[Rig];
            ComponentPose.SetNum(Mesh->BoneSpaceTransforms.Num());
            for(int32 Bone=0;Bone<ComponentPose.Num();++Bone)
                ComponentPose[Bone]=Mesh->GetSocketTransform(Mesh->GetBoneName(Bone),RTS_Component);
        }
    }
    if(bGroundedObjectInteraction||bPreserveTaskAuthoredPose)
    {
        GroundedAuthoredLocalPose[0]=SourceSkeletalMesh->BoneSpaceTransforms;
        GroundedAuthoredLocalPose[1]=TargetSkeletalMesh->BoneSpaceTransforms;
    }
    // Geometry diagnostics need vertex identities, not a pose correction.
    // Build each visible hand cache once; GetReplayStatus skins the final pose.
    if(bPreserveTaskAuthoredPose&&bGroundedObjectInteraction)
    {
        for (UPoseableMeshComponent* Mesh : {SourceSkeletalMesh, TargetSkeletalMesh})
        {
            const auto& Cache = Mesh == SourceSkeletalMesh ? SourceHandSurfaceCache : TargetHandSurfaceCache;
            if (Mesh->IsVisible() && Cache.MeshAsset != Mesh->GetSkinnedAsset())
                RefreshHandSurfaceVertices(Mesh); // Missing hand geometry is reported as unavailable.
        }
    }
    GripTracks[0].bTorsoAuthoredValid=SourceSkeletalMesh->BoneSpaceTransforms.IsValidIndex(PreviousSourceSpine);
    if(GripTracks[0].bTorsoAuthoredValid)
        GripTracks[0].TorsoAuthoredLocalRotation=SourceSkeletalMesh->BoneSpaceTransforms[
            PreviousSourceSpine].GetRotation().GetNormalized();
    GripTracks[1].bTorsoAuthoredValid=false;
    GripTracks[1].TorsoReachDeviationDegrees=0.0;
    GripTracks[1].TorsoObjectClearanceCm=0.0;
    const int32 TargetTorsoIndex=TargetSkeletalMesh->GetBoneIndex(ReplayLandmark(TargetSkeletalMesh,TEXT("reach_torso")));
    if(TargetSkeletalMesh->BoneSpaceTransforms.IsValidIndex(TargetTorsoIndex))
    {
        GripTracks[1].TorsoAuthoredLocalRotation=TargetSkeletalMesh
            ->BoneSpaceTransforms[TargetTorsoIndex].GetRotation().GetNormalized();
        GripTracks[1].bTorsoAuthoredValid=true;

    }
    if(!UpdateGraspReference(FrameA,FrameB,BlendAlpha))
        return Fail(TEXT("Cannot map the reference grasp to the replayed hands"));
    for (int32 Track=0; Track<2; ++Track)
        if (!ApplyPickupFootPlant(Track,InteractionSample))
            return Fail(TEXT("Cannot solve pickup support with the configured leg chain"));
    GripTracks[0].LeftHandContactErrorCm=GripTracks[0].RightHandContactErrorCm=0.0;
    GripTracks[1].LeftHandContactErrorCm=GripTracks[1].RightHandContactErrorCm=0.0;
    GripTracks[0].LeftHandSurfaceDistanceCm=GripTracks[0].RightHandSurfaceDistanceCm=0.0;
    GripTracks[1].LeftHandSurfaceDistanceCm=GripTracks[1].RightHandSurfaceDistanceCm=0.0;
    GripTracks[0].LeftHandContactAlpha=GripTracks[0].RightHandContactAlpha=0.0;
    GripTracks[1].LeftHandContactAlpha=GripTracks[1].RightHandContactAlpha=0.0;
    GripTracks[0].LeftElbowPoleAlignment=GripTracks[0].RightElbowPoleAlignment=1.0;
    GripTracks[1].LeftElbowPoleAlignment=GripTracks[1].RightElbowPoleAlignment=1.0;
    if(bHandDrivenObject)
    {
        if(SourceSkeletalMesh->IsVisible()
            &&(((!bContinuousInteractionGrasp||GetInteractionHandAlpha(true)>KINDA_SMALL_NUMBER)&&!GripTracks[0].LeftHandState.bHasObjectAnchor)
                ||((!bContinuousInteractionGrasp||GetInteractionHandAlpha(false)>KINDA_SMALL_NUMBER)&&!GripTracks[0].RightHandState.bHasObjectAnchor))
            &&!RefreshHandSurfaceVertices(SourceSkeletalMesh))
            return Fail(TEXT("Custom-object carry requires readable source hand skin vertices"));
        if(TargetSkeletalMesh->IsVisible()
            &&(((!bContinuousInteractionGrasp||GetInteractionHandAlpha(true)>KINDA_SMALL_NUMBER)&&!GripTracks[1].LeftHandState.bHasObjectAnchor)
                ||((!bContinuousInteractionGrasp||GetInteractionHandAlpha(false)>KINDA_SMALL_NUMBER)&&!GripTracks[1].RightHandState.bHasObjectAnchor))
            &&!RefreshHandSurfaceVertices(TargetSkeletalMesh))
            return Fail(TEXT("Custom-object carry requires readable target hand skin vertices"));
    }
    GripTracks[0].LeftHandContactErrorActor=GripTracks[0].RightHandContactErrorActor=FVector::ZeroVector;
    GripTracks[1].LeftHandContactErrorActor=GripTracks[1].RightHandContactErrorActor=FVector::ZeroVector;
    GripTracks[0].LeftHandDesiredContactActor=GripTracks[0].RightHandDesiredContactActor=FVector::ZeroVector;
    GripTracks[1].LeftHandDesiredContactActor=GripTracks[1].RightHandDesiredContactActor=FVector::ZeroVector;
    GripTracks[0].LeftWristToContactActor=GripTracks[0].RightWristToContactActor=FVector::ZeroVector;
    GripTracks[1].LeftWristToContactActor=GripTracks[1].RightWristToContactActor=FVector::ZeroVector;
    TArray<FTransform> ObjectTransforms; ObjectTransforms.SetNum(ObjectParts.Num());
    TArray<uint8> AuthoredObjectMotionStarted; AuthoredObjectMotionStarted.SetNumZeroed(ObjectParts.Num());
    for(int32 I=0;I<ObjectParts.Num();++I)
    {
        const FTransform A=SamplePackedTransform(TargetBytes,Frames,ManifestPartCount,ObjectTransformIndices[I],FrameA);
        const FTransform B=SamplePackedTransform(TargetBytes,Frames,ManifestPartCount,ObjectTransformIndices[I],FrameB);
        if(A.ContainsNaN()||B.ContainsNaN())return Fail(TEXT("Invalid object transform"));
        FTransform Blended; Blended.Blend(A,B,BlendAlpha); Blended.NormalizeRotation();
        // Both packed object roles are exported in the shared target replay
        // scene. SourceOffset separates the SMPL-X skeletal component only;
        // applying it again to source_object displaces the prop by 600 cm from
        // the source hands in the standard +/-300 cm comparison layout.
        Blended.SetLocation(Blended.GetLocation()+TargetOffset);
        ObjectTransforms[I]=Blended;
    }
    if(bHandDrivenObject)
    {
        const FTransform ActorWorld=GetActorTransform();
        for(int32 I=0;I<ObjectTransforms.Num();++I)
        {
            if(!TaskObjectLatchStates.IsValidIndex(I))continue;
            const bool bSourceObject=ObjectRoles[I].Equals(TEXT("source_object"),ESearchCase::IgnoreCase);
            if(!bSourceObject && !ObjectRoles[I].Equals(TEXT("target_object"),ESearchCase::IgnoreCase))continue;
            FTaskObjectLatchState& Latch=TaskObjectLatchStates[I];
            if(!bGroundedObjectInteraction&&!bContinuousInteractionGrasp)
            {
                Latch.CarryNominalWorld=ActorWorld.TransformPosition(
                    ObjectTransforms[I].GetLocation()+TaskObjectOffset);
                Latch.PreviousCarryCorrectionWorld=Latch.CarryCorrectionWorld;
                Latch.PreviousCarryCorrectionStep=Latch.CarryCorrectionStep;
                Latch.CarryCorrectionWorld=FVector::ZeroVector;
                Latch.CarryCorrectionStep=FVector::ZeroVector;
            }
            if(!Latch.bHasAuthoredReference)
            {
                Latch.InitialAuthoredRelative=ObjectTransforms[I];
                Latch.bHasAuthoredReference=true;
                // Retargeted object tracks may retain optimizer jitter after
                // the source prop has landed. Grip timing belongs to the original
                // performance, not that target-specific residual motion.
                const FString ReferenceRole = GraspReferenceTrack==0 ? TEXT("source_object") : TEXT("target_object");
                const int32 ReferencePart = ObjectRoles.IndexOfByKey(ReferenceRole);
                const int32 TimingTransformIndex = ObjectTransformIndices.IsValidIndex(ReferencePart)
                    ? ObjectTransformIndices[ReferencePart] : ObjectTransformIndices[I];
                // Find the first real authored prop movement from the packed
                // source track. A cumulative 1 cm / 2 degree threshold delays
                // pickup by several frames (v34 first lifts at frame 50, but
                // crosses those thresholds at frame 53). Ignore sub-noise
                // changes, require two consecutive meaningful frame deltas,
                // and still accept a single unmistakable movement step.
                constexpr double TranslationNoiseFloorCm=0.05;
                constexpr double RotationNoiseFloorDegrees=0.10;
                constexpr double StrongTranslationStepCm=0.5;
                constexpr double StrongRotationStepDegrees=1.0;
                int32 PreviousMeaningfulFrame=INDEX_NONE;
                for(int32 Sample=1;Sample<Frames;++Sample)
                {
                    const FTransform Previous=SamplePackedTransform(
                        TargetBytes,Frames,ManifestPartCount,
                        TimingTransformIndex,static_cast<float>(Sample-1));
                    const FTransform Current=SamplePackedTransform(
                        TargetBytes,Frames,ManifestPartCount,
                        TimingTransformIndex,static_cast<float>(Sample));
                    const double TranslationStep=FVector::Distance(
                        Previous.GetLocation(),Current.GetLocation());
                    const double RotationStepDegrees=FMath::RadiansToDegrees((
                        Previous.GetRotation().Inverse()*Current.GetRotation()
                    ).GetAngle());
                    const bool bMeaningfulStep=
                        TranslationStep>TranslationNoiseFloorCm
                        ||RotationStepDegrees>RotationNoiseFloorDegrees;
                    const bool bStrongStep=
                        TranslationStep>StrongTranslationStepCm
                        ||RotationStepDegrees>StrongRotationStepDegrees;
                    if(bStrongStep)
                    {
                        Latch.AuthoredMotionStartSample=Sample;
                        break;
                    }
                    if(bMeaningfulStep)
                    {
                        if(PreviousMeaningfulFrame==Sample-1)
                        {
                            Latch.AuthoredMotionStartSample=
                                PreviousMeaningfulFrame;
                            break;
                        }
                        PreviousMeaningfulFrame=Sample;
                    }
                    else PreviousMeaningfulFrame=INDEX_NONE;
                }
                // Phase metadata marks the beginning of ``place``, not the
                // instant when the original prop reaches its lowest support.
                // Track the last real authored prop movement separately so the
                // replacement remains attached to the hands throughout lowering.
                int32 LastMeaningfulSample=INDEX_NONE;
                for(int32 Sample=1;Sample<Frames;++Sample)
                {
                    const FTransform Previous=SamplePackedTransform(
                        TargetBytes,Frames,ManifestPartCount,
                        TimingTransformIndex,static_cast<float>(Sample-1));
                    const FTransform Current=SamplePackedTransform(
                        TargetBytes,Frames,ManifestPartCount,
                        TimingTransformIndex,static_cast<float>(Sample));
                    const double TranslationStep=FVector::Distance(
                        Previous.GetLocation(),Current.GetLocation());
                    const double RotationStepDegrees=FMath::RadiansToDegrees((
                        Previous.GetRotation().Inverse()*Current.GetRotation()
                    ).GetAngle());
                    if(TranslationStep>TranslationNoiseFloorCm
                        ||RotationStepDegrees>RotationNoiseFloorDegrees)
                        LastMeaningfulSample=Sample;
                }
                Latch.AuthoredMotionStopSample=LastMeaningfulSample;
                if(bGroundedObjectInteraction)
                {
                    Latch.AuthoredMotionStartSample=GripFullSample;
                    Latch.AuthoredMotionStopSample=GripReleaseStartSample;
                }
            }
            if(!Latch.bInitialized)
            {
                FTransform Initial=ObjectTransforms[I];
                Initial.SetLocation(Initial.GetLocation()+TaskObjectOffset);
                Initial.SetLocation(ActorWorld.TransformPosition(Initial.GetLocation()));
                Initial.SetRotation(ActorWorld.GetRotation()*Initial.GetRotation());
                Latch.InitialWorld=Initial;
                Latch.LastDrivenWorld=Initial;
                Latch.bInitialized=true;
            }
            const double AuthoredDisplacement=FVector::Distance(
                ObjectTransforms[I].GetLocation(),
                Latch.InitialAuthoredRelative.GetLocation());
            const double AuthoredTurn=(
                Latch.InitialAuthoredRelative.GetRotation().Inverse()
                *ObjectTransforms[I].GetRotation()).GetAngle();
            Latch.AuthoredDisplacementCm=AuthoredDisplacement;
            Latch.AuthoredTurnDegrees=FMath::RadiansToDegrees(AuthoredTurn);
            const bool bAuthoredMotionStarted=
                Latch.AuthoredMotionStartSample>=0.0
                &&FMath::Lerp(static_cast<double>(FrameA),
                    static_cast<double>(FrameB),
                    static_cast<double>(BlendAlpha))
                    +KINDA_SMALL_NUMBER>=Latch.AuthoredMotionStartSample;
            Latch.bAuthoredObjectMotionActive=bAuthoredMotionStarted;
            const double CurrentSample=FMath::Lerp(
                static_cast<double>(FrameA),static_cast<double>(FrameB),
                static_cast<double>(BlendAlpha));
            Latch.TemporalGripAlpha=GetTemporalGripAlpha(Latch,CurrentSample,true);
            AuthoredObjectMotionStarted[I]=bAuthoredMotionStarted?1:0;
            // Freeze the support pose only until the source clip begins moving
            // the prop. After that onset, the authored track remains the sole
            // continuous prop signal. A lost/retargeted contact therefore
            // cannot freeze the prop at a stale LastDrivenWorld transform.
            if(!bAuthoredMotionStarted)
            {
                const FTransform& HeldWorld=Latch.InitialWorld;
                ObjectTransforms[I].SetLocation(
                    ActorWorld.InverseTransformPosition(HeldWorld.GetLocation())
                        -TaskObjectOffset);
                ObjectTransforms[I].SetRotation(
                    ActorWorld.GetRotation().Inverse()*HeldWorld.GetRotation());
            }
        }
    }
    GripTracks[0].ObjectHandDriveErrorCm=GripTracks[1].ObjectHandDriveErrorCm=0.0;
    if(bHandDrivenObject)
    {
        auto FitObjectToHands=[this](
            UPoseableMeshComponent* Mesh,FHandContactState& LeftState,
            FHandContactState& RightState,
            double& FollowAlpha,double& FitErrorCm,
            double& LeftErrorCm,double& RightErrorCm,
            FTransform& ObjectTransform,const FVector& LocalCenter,
            const FVector& LocalHalfExtent,
            const double AuthoredGripAcquireDistanceCm,
            const double TemporalGripAlpha,
            const double AcquisitionSample)->bool
        {
            // A hidden counterpart mesh still has a valid evaluated pose.
            // Visibility is a render/capture choice and must not disable the
            // kinematic object update for the currently selected embodiment.
            if(!Mesh||(bContinuousInteractionGrasp&&!Mesh->IsVisible()))
            {
                FollowAlpha=0.0;
                return true;
            }
            FVector LeftError,RightError,LeftDesired,RightDesired;
            FVector LeftWristToContact,RightWristToContact;
            FVector LeftAnchor,RightAnchor;
            double LeftAlpha=0.0,RightAlpha=0.0;
            // Establish material contacts from the authored grasp pose, not
            // from the approaching hands at the beginning of the IK fade.
            // Otherwise both hands can clamp to the same remote box corner.
            // Sample once on the selected rig, then restore the displayed pose;
            // no root, pelvis, or animation asset is changed by calibration.
            if(Mesh->IsVisible()&&TemporalGripAlpha>KINDA_SMALL_NUMBER
                &&AcquisitionSample>=0.0
                &&!LeftState.bHasObjectAnchor&&!RightState.bHasObjectAnchor)
            {
                TGuardValue<double> ContactSampleGuard(InteractionSample,AcquisitionSample);
                const auto DisplayedPose=Mesh->BoneSpaceTransforms;
                const bool bSource=Mesh==SourceSkeletalMesh;
                const FVector DisplayedMeshLocation=Mesh->GetRelativeLocation();
                const FVector DisplayedTaskOffset=TaskObjectOffset;
                const FString Role=bSource?TEXT("source_object"):TEXT("target_object");
                const int32 ObjectIndex=ObjectRoles.IndexOfByKey(Role);
                if(!ObjectTransformIndices.IsValidIndex(ObjectIndex))return false;
                FTransform AcquisitionObject=SamplePackedTransform(TargetBytes,
                    Frames,ManifestPartCount,ObjectTransformIndices[ObjectIndex],
                    AcquisitionSample);
                AcquisitionObject.SetLocation(
                    AcquisitionObject.GetLocation()+TargetOffset);
                // Contact labels belong to the original clip's common frame.
                // Navigation relocates the pelvis and prop independently; using
                // those task offsets here labels a remote corner as the grasp.
                Mesh->SetRelativeLocation(bSource
                    ?SourceBaseRelativeLocation:TargetBaseRelativeLocation);
                TaskObjectOffset=FVector::ZeroVector;
                bool bCaptured=UpdatePoseBlend(Mesh,
                    bSource?SourceSamplerA:TargetSamplerA,
                    bSource?SourceSamplerB:TargetSamplerB,
                    bSource?SourceAnimation:TargetAnimation,
                    AcquisitionSample,AcquisitionSample,0.0f)
                    &&RefreshHandSurfaceVertices(Mesh);
                if(bCaptured)
                {
                    // Discard approach-only face/vertex selections. Neither
                    // hand is yet latched, so this cannot alter a held grasp.
                    LeftState.Reset(); RightState.Reset();
                    bCaptured=ApplyTaskObjectHandIK(Mesh,AcquisitionObject,
                        LocalCenter,LocalHalfExtent,true,LeftErrorCm,LeftAlpha,LeftError,LeftDesired,
                        LeftWristToContact,nullptr,nullptr,1.0,false,true,
                        &LeftAnchor,AuthoredGripAcquireDistanceCm)
                        &&ApplyTaskObjectHandIK(Mesh,AcquisitionObject,
                        LocalCenter,LocalHalfExtent,false,RightErrorCm,RightAlpha,RightError,RightDesired,
                        RightWristToContact,nullptr,nullptr,1.0,false,true,
                        &RightAnchor,AuthoredGripAcquireDistanceCm);
                    UE_LOG(LogTemp,Display,TEXT("Carry grasp calibration rig=%s sample=%.1f left=%s right=%s separation=%.2f cm"),
                        *Mesh->GetSkinnedAsset()->GetName(),AcquisitionSample,
                        *LeftAnchor.ToString(),*RightAnchor.ToString(),
                        FVector::Distance(LeftAnchor,RightAnchor));
                }
                TaskObjectOffset=DisplayedTaskOffset;
                Mesh->SetRelativeLocation(DisplayedMeshLocation);
                Mesh->BoneSpaceTransforms=DisplayedPose;
                Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
                if(!bCaptured||!RefreshHandSurfaceVertices(Mesh))return false;
            }
            if(!ApplyTaskObjectHandIK(Mesh,ObjectTransform,LocalCenter,
                    LocalHalfExtent,true,
                    LeftErrorCm,LeftAlpha,LeftError,LeftDesired,
                    LeftWristToContact,nullptr,nullptr,TemporalGripAlpha,false,true,
                    &LeftAnchor,AuthoredGripAcquireDistanceCm)
                ||!ApplyTaskObjectHandIK(Mesh,ObjectTransform,LocalCenter,
                    LocalHalfExtent,false,
                    RightErrorCm,RightAlpha,RightError,RightDesired,
                    RightWristToContact,nullptr,nullptr,TemporalGripAlpha,false,true,
                    &RightAnchor,AuthoredGripAcquireDistanceCm))
                return false;
            {
                auto& Grip=GripTracks[Mesh==SourceSkeletalMesh?0:1];
                Grip.LeftHandContactAlpha=LeftAlpha;
                Grip.RightHandContactAlpha=RightAlpha;
                Grip.LeftWristToContactActor=LeftWristToContact;
                Grip.RightWristToContactActor=RightWristToContact;
                Grip.LeftHandContactErrorActor=LeftError;
                Grip.RightHandContactErrorActor=RightError;
                Grip.LeftHandDesiredContactActor=LeftDesired;
                Grip.RightHandDesiredContactActor=RightDesired;
            }
            // Capture the grip geometry once. During acquisition the authored
            // object track remains the parent signal; after ownership transfer
            // the caller fits prop translation to these fixed local anchors.
            FollowAlpha=(LeftState.bHasObjectAnchor||RightState.bHasObjectAnchor)
                ?TemporalGripAlpha:0.0;
            FitErrorCm=0.0;
            return true;
        };

        TArray<int32> HandFitOrder;
        HandFitOrder.Reserve(ObjectParts.Num());
        for(int32 I=0;I<ObjectParts.Num();++I)
            if(ObjectRoles[I].Equals(TEXT("source_object"),
                    ESearchCase::IgnoreCase))HandFitOrder.Add(I);
        for(int32 I=0;I<ObjectParts.Num();++I)
            if(ObjectRoles[I].Equals(TEXT("target_object"),
                    ESearchCase::IgnoreCase))HandFitOrder.Add(I);
        for(const int32 I:HandFitOrder)
        {
            if(!TaskObjectLatchStates.IsValidIndex(I))continue;
            const double CurrentSample=FMath::Lerp(
                static_cast<double>(FrameA),static_cast<double>(FrameB),
                static_cast<double>(BlendAlpha));
            const bool bAuthoredMotionActive=AuthoredObjectMotionStarted.IsValidIndex(I)
                &&AuthoredObjectMotionStarted[I]!=0;
            const bool bSource=ObjectRoles[I].Equals(TEXT("source_object"),ESearchCase::IgnoreCase);
            auto* Mesh=bSource?SourceSkeletalMesh:TargetSkeletalMesh;
            auto& Grip=GripTracks[bSource?0:1];
            auto& Latch=TaskObjectLatchStates[I];
            const FTransform Authored=ObjectTransforms[I];
            if(!FitObjectToHands(Mesh,Grip.LeftHandState,Grip.RightHandState,Grip.ObjectHandDriveAlpha,
                    Grip.ObjectHandDriveErrorCm,Grip.LeftHandContactErrorCm,Grip.RightHandContactErrorCm,
                    ObjectTransforms[I],ObjectLocalCenters[I],ObjectLocalHalfExtents[I],
                    bAuthoredMotionActive?8.0:0.0,Latch.TemporalGripAlpha,
                    FMath::Max(Latch.AuthoredMotionStartSample,GripFullSample)))
                return Fail(TEXT("Cannot fit task object to hand anchors"));

            const double PreviousSample=FMath::Lerp(double(CurrentSampleA),double(CurrentSampleB),double(CurrentBlendAlpha));
            if(Latch.AuthoredMotionStartSample>=0.0)
            {
                if(CurrentSample<Latch.AuthoredMotionStartSample&&PreviousSample>=Latch.AuthoredMotionStartSample)
                    Latch.HandOwnershipAlpha=0.0;
                const double T=FMath::Clamp((CurrentSample-Latch.AuthoredMotionStartSample)
                    /FMath::Max(1.0,double(FramesPerSecond)),0.0,1.0);
                Latch.HandOwnershipAlpha=FMath::Max(Latch.HandOwnershipAlpha,T*T*(3.0-2.0*T));
            }
            const double Ownership=GetObjectHandOwnershipAlpha(Latch,CurrentSample);
            if(Ownership>KINDA_SMALL_NUMBER&&Grip.ObjectHandDriveAlpha>KINDA_SMALL_NUMBER)
            {
                FTransform Fitted=ObjectTransforms[I];
                if(!RefitHandDrivenObjectFromHands(Mesh,Grip.LeftHandState,Grip.RightHandState,
                        ObjectLocalCenters[I],ObjectLocalHalfExtents[I],Grip.LeftWristToContactActor,
                        Grip.RightWristToContactActor,Grip.LeftHandContactAlpha,Grip.RightHandContactAlpha,
                        Grip.ObjectHandDriveAlpha,Grip.ObjectHandDriveErrorCm,Grip.LeftHandContactErrorCm,
                        Grip.RightHandContactErrorCm,Grip.LeftHandContactErrorActor,Grip.RightHandContactErrorActor,Fitted))
                    return Fail(TEXT("Cannot drive task object from hand anchors"));
                ObjectTransforms[I].Blend(Authored,Fitted,float(FMath::Clamp(Latch.TemporalGripAlpha*Ownership,0.0,1.0)));
                ObjectTransforms[I].NormalizeRotation();
            }
            FollowCarryingBody(Mesh,I,CurrentSample,ObjectTransforms[I],true);
            if(bSource)
            {
                constexpr double SourceGripContactToleranceCm=1.0;
                const bool bSourceHandTouchesObject=
                    GripTracks[0].LeftHandContactAlpha>=0.5
                        ||GripTracks[0].RightHandContactAlpha>=0.5;
                const bool bSourceSurfaceTouchesObject=
                    GripTracks[0].LeftHandSurfaceDistanceCm
                        <=SourceGripContactToleranceCm
                    ||GripTracks[0].RightHandSurfaceDistanceCm
                        <=SourceGripContactToleranceCm;
                if(!bSourceGripContactStarted&&bSourceHandTouchesObject
                    &&bSourceSurfaceTouchesObject)
                {
                    bSourceGripContactStarted=true;
                    SourceGripContactSample=FMath::Lerp(
                        static_cast<double>(FrameA),
                        static_cast<double>(FrameB),
                        static_cast<double>(BlendAlpha));
                }
            }
        }
    }
    for(int32 I=0;I<ObjectParts.Num();++I)
    {
        ObjectParts[I]->SetRelativeLocationAndRotation(
            ObjectTransforms[I].GetLocation()+TaskObjectOffset,
            ObjectTransforms[I].GetRotation());
    }
    for(int32 I=0;I<ObjectParts.Num();++I)
    {
        const bool bSource=ObjectRoles[I].Equals(TEXT("source_object"),ESearchCase::IgnoreCase);
        if(!bSource&&!ObjectRoles[I].Equals(TEXT("target_object"),ESearchCase::IgnoreCase))continue;
        const int32 Track=bSource?0:1;
        auto* Mesh=bSource?SourceSkeletalMesh:TargetSkeletalMesh;
        if(!Mesh->IsVisible()||!ShouldAdaptTaskHands())continue;
        auto& Grip=GripTracks[Track];
        const int32 TorsoIndex=bSource?PreviousSourceSpine:TargetTorsoIndex;
        AlignCarriedTrunk(Mesh,I,InteractionSample);
        if(Grip.bTorsoAuthoredValid&&!bObjectRelativePose)
        {
            // Start close to the previous correction and decay toward the native
            // pose. Reach iterations may refine it inside the same temporal ball.
            const double Angle=Grip.PreviousTorsoCorrection.GetAngle();
            const double ReturnStep=FMath::DegreesToRadians(30.0/FMath::Max(FramesPerSecond,1.0f));
            const FQuat InitialCorrection=Angle>ReturnStep
                ?FQuat::Slerp(Grip.PreviousTorsoCorrection,FQuat::Identity,ReturnStep/Angle).GetNormalized()
                :FQuat::Identity;
            Mesh->BoneSpaceTransforms[TorsoIndex].SetRotation(
                (InitialCorrection*Grip.TorsoAuthoredLocalRotation).GetNormalized());
            Mesh->MarkRefreshTransformDirty();
            Mesh->RefreshBoneTransforms();
        }
        FVector LeftError,RightError,LeftDesired,RightDesired;
        FVector LeftWristToContact,RightWristToContact;
        const double TemporalGripAlpha=TaskObjectLatchStates.IsValidIndex(I)
            ?TaskObjectLatchStates[I].TemporalGripAlpha:0.0;
        if(!ApplyTaskObjectHandIK(Mesh,ObjectTransforms[I],ObjectLocalCenters[I],ObjectLocalHalfExtents[I],true,Grip.LeftHandContactErrorCm,Grip.LeftHandContactAlpha,LeftError,LeftDesired,LeftWristToContact,nullptr,nullptr,TemporalGripAlpha)
            ||!ApplyTaskObjectHandIK(Mesh,ObjectTransforms[I],ObjectLocalCenters[I],ObjectLocalHalfExtents[I],false,Grip.RightHandContactErrorCm,Grip.RightHandContactAlpha,RightError,RightDesired,RightWristToContact,nullptr,nullptr,TemporalGripAlpha))
            return Fail(TEXT("Cannot apply task hand IK"));
        FVector LeftTarget=LeftDesired,RightTarget=RightDesired;
        const double LeftAlpha=Grip.LeftHandContactAlpha,RightAlpha=Grip.RightHandContactAlpha;
        // G1's arms are shorter than the source human's. Refine the torso
        // reach from the measured palm residual and stop as soon as both
        // hands are within the contact threshold. The bounded loop replaces
        // fixed duplicated passes and does not translate or scale any bone.
        for(int32 ReachIteration=0;ReachIteration<6;++ReachIteration)
        {
            FVector ReachError=FVector::ZeroVector; int32 ReachCount=0;
            // Fade torso reach with the same temporal grip envelope as the
            // arm IK. The old 0.99 cutoff removed the entire correction on
            // the first release frame (alpha 1.00 -> 0.97), producing the
            // visible shoulder/head snap at place-down.
            if(LeftAlpha>0.05&&Grip.LeftHandContactErrorCm>0.5)
            {ReachError+=LeftError*LeftAlpha;++ReachCount;}
            if(RightAlpha>0.05&&Grip.RightHandContactErrorCm>0.5)
            {ReachError+=RightError*RightAlpha;++ReachCount;}
            if(ReachCount==0)break;
            ReachError/=static_cast<double>(ReachCount);
            ReachError*=0.5;
            if(!ApplyTaskObjectTorsoReach(Mesh,ReachError)
                ||!ApplyTaskObjectHandIK(Mesh,ObjectTransforms[I],ObjectLocalCenters[I],ObjectLocalHalfExtents[I],true,Grip.LeftHandContactErrorCm,Grip.LeftHandContactAlpha,LeftError,LeftDesired,LeftWristToContact,&LeftTarget,&LeftWristToContact,LeftAlpha)
                ||!ApplyTaskObjectHandIK(Mesh,ObjectTransforms[I],ObjectLocalCenters[I],ObjectLocalHalfExtents[I],false,Grip.RightHandContactErrorCm,Grip.RightHandContactAlpha,RightError,RightDesired,RightWristToContact,&RightTarget,&RightWristToContact,RightAlpha))
                return Fail(TEXT("Cannot apply torso reach compensation"));
        }
        // With a rate-limited elbow the common body translation, rather
        // than a one-frame joint snap, must absorb most reach changes.
        // Iterate to the same 2 cm hand-contact criterion instead of
        // stopping after four coarse corrections.
        for(int32 RootIteration=0;RootIteration<12;++RootIteration)
        {
            FVector RootReachError=FVector::ZeroVector; int32 RootReachCount=0;
            if(LeftAlpha>0.05&&Grip.LeftHandContactErrorCm>0.5){RootReachError+=LeftError;++RootReachCount;}
            if(RightAlpha>0.05&&Grip.RightHandContactErrorCm>0.5){RootReachError+=RightError;++RootReachCount;}
            if(RootReachCount==0)break;
            RootReachError/=static_cast<double>(RootReachCount);
            if(!ApplyTaskObjectRootReach(Mesh,RootReachError)
                ||!ApplyTaskObjectHandIK(Mesh,ObjectTransforms[I],ObjectLocalCenters[I],ObjectLocalHalfExtents[I],true,Grip.LeftHandContactErrorCm,Grip.LeftHandContactAlpha,LeftError,LeftDesired,LeftWristToContact,&LeftTarget,&LeftWristToContact,LeftAlpha)
                ||!ApplyTaskObjectHandIK(Mesh,ObjectTransforms[I],ObjectLocalCenters[I],ObjectLocalHalfExtents[I],false,Grip.RightHandContactErrorCm,Grip.RightHandContactAlpha,RightError,RightDesired,RightWristToContact,&RightTarget,&RightWristToContact,RightAlpha))
                return Fail(TEXT("Cannot apply root reach compensation"));
        }
        // Morphology retargeting can place a short G1 torso inside a box
        // even when both wrists already match the authored contacts. Keep
        // the searched/navigation stance as the authority, and move only
        // the virtual root far enough away to maintain torso clearance.
        // Re-solve the arms once after this final root correction; do not
        // run root reach again or it would undo the clearance constraint.
        const bool bHeldBox=bHandDrivenObject&&!bGroundedObjectInteraction&&ObjectHasBoxSurface[I];
        if(!bHeldBox && !ApplyTaskObjectTorsoClearance(Mesh,ObjectTransforms[I],
                ObjectLocalCenters[I],ObjectLocalHalfExtents[I]))
            return Fail(TEXT("Cannot enforce torso/object clearance"));
        // The fit above used the authored shoulders. Once torso reach and
        // clearance are applied, the same airborne grasp may be outside the
        // final arm workspace. Preserve the object's material anchors and
        // orientation while projecting its position into that workspace.
        if(bHandDrivenObject&&!bGroundedObjectInteraction&&TaskObjectLatchStates.IsValidIndex(I))
        {
            const FTaskObjectLatchState& Latch=TaskObjectLatchStates[I];
            const double Sample=FMath::Lerp(double(FrameA),double(FrameB),double(BlendAlpha));
            const double Ownership=GetObjectHandOwnershipAlpha(Latch,Sample)*TemporalGripAlpha
                *(1.-CarriedBodyWeight(Latch,Sample));
            if(Ownership>KINDA_SMALL_NUMBER)
            {
                FVector Correction=(ProjectHeldObjectToReach(Mesh,ObjectTransforms[I],bContinuousInteractionGrasp)
                    -ObjectTransforms[I].GetLocation())*Ownership;
                ObjectTransforms[I].AddToTranslation(Correction);
                if(bHeldBox)
                {
                    const FVector Separation=HeldBoxBodySeparation(Mesh,I,ObjectTransforms[I])*Ownership;
                    ObjectTransforms[I].AddToTranslation(Separation);
                    Correction+=Separation;
                }
                LeftTarget+=Correction;
                RightTarget+=Correction;
            }
        }
        if(!ApplyTaskObjectHandIK(Mesh,ObjectTransforms[I],
                ObjectLocalCenters[I],ObjectLocalHalfExtents[I],
                true,Grip.LeftHandContactErrorCm,
                Grip.LeftHandContactAlpha,LeftError,LeftDesired,
                LeftWristToContact,&LeftTarget,&LeftWristToContact,LeftAlpha)
            ||!ApplyTaskObjectHandIK(Mesh,ObjectTransforms[I],
                ObjectLocalCenters[I],ObjectLocalHalfExtents[I],
                false,Grip.RightHandContactErrorCm,
                Grip.RightHandContactAlpha,RightError,RightDesired,
                RightWristToContact,&RightTarget,&RightWristToContact,RightAlpha))
            return Fail(TEXT("Cannot enforce torso/object clearance"));
        Grip.LeftHandContactErrorActor=LeftError;
        Grip.RightHandContactErrorActor=RightError;
        Grip.LeftHandDesiredContactActor=LeftDesired;
        Grip.RightHandDesiredContactActor=RightDesired;
        Grip.LeftWristToContactActor=LeftWristToContact;
        Grip.RightWristToContactActor=RightWristToContact;
    }
    if(bHandDrivenObject)
    {
        // The prop is the causal parent during a grasp. Keep its authored,
        // continuously sampled transform after arm/root IK; feeding the solved
        // hands back into the prop here creates a hand -> prop -> hand loop and
        // exposes every IK residual as visible one-frame jitter.
        for(int32 I=0;I<ObjectParts.Num();++I)
        {
            if(!AuthoredObjectMotionStarted.IsValidIndex(I)
                ||AuthoredObjectMotionStarted[I]==0)continue;
            const bool bContactActive=TaskObjectLatchStates.IsValidIndex(I)
                &&TaskObjectLatchStates[I].TemporalGripAlpha>0.05;
            CacheHandDrivenObjectWorldTransform(I,ObjectTransforms[I],
                bContactActive,
                AuthoredObjectMotionStarted.IsValidIndex(I)
                    &&AuthoredObjectMotionStarted[I]!=0);
            ObjectParts[I]->SetRelativeLocationAndRotation(
                ObjectTransforms[I].GetLocation()+TaskObjectOffset,
                ObjectTransforms[I].GetRotation());
        }
    }
    if(!bGroundedObjectInteraction)
    {
        ResolveBoxHandPenetration(SourceSkeletalMesh);
        ResolveBoxHandPenetration(TargetSkeletalMesh);
    }
    if(bHandDrivenObject||bGroundedObjectInteraction||bContinuousInteractionGrasp)
    {
        ClampReplayHinges(SourceSkeletalMesh);
        ClampReplayHinges(TargetSkeletalMesh);
        if(bGroundedObjectInteraction)
            for(UPoseableMeshComponent* Mesh : {SourceSkeletalMesh,TargetSkeletalMesh})
                ResolveBoxHandPenetration(Mesh);
    }
    UpdateCameraMounts(FrameA,FrameB,BlendAlpha);
    CurrentSampleA=FrameA; CurrentSampleB=FrameB; CurrentBlendAlpha=BlendAlpha;
    CurrentFrame=FMath::RoundToInt(FMath::Lerp(FrameA,FrameB,BlendAlpha));
    Error.Empty(); return true;
}

bool AG1ReplayActor::AttachReplaySensor(AActor* InSensorActor,const FString& Embodiment,const FString& View,const FVector OffsetLocation,const FRotator OffsetRotation)
{
    if(!IsValid(InSensorActor)||!IsValid(InSensorActor->GetRootComponent()))return Fail(TEXT("Invalid replay sensor"));
    const FString TrackName = Embodiment.TrimStartAndEnd().ToLower();
    int32 Index = CameraMountNames.IndexOfByKey(TrackName + TEXT(":") + View.ToLower());
    if (Index == INDEX_NONE)
    {
        const int32 Side = TrackName == TrackIdentities[0] ? 0 : TrackName == TrackIdentities[1] ? 1 : INDEX_NONE;
        if (Side != INDEX_NONE)
            Index = CameraBindings.IndexOfByPredicate([&](const FReplayCameraBinding& Binding)
            { return Binding.Side == Side && Binding.View.Equals(View, ESearchCase::IgnoreCase); });
    }
    if (!CameraMounts.IsValidIndex(Index)) return Fail(TEXT("Replay has no requested camera mount"));
    USceneComponent* SensorRoot=InSensorActor->GetRootComponent(); SensorRoot->AttachToComponent(CameraMounts[Index],FAttachmentTransformRules::SnapToTargetNotIncludingScale);
    SensorRoot->SetRelativeLocation(OffsetLocation,false,nullptr,ETeleportType::TeleportPhysics); SensorRoot->SetRelativeRotation(OffsetRotation,false,nullptr,ETeleportType::TeleportPhysics); SensorRoot->SetRelativeScale3D(FVector::OneVector);
    Error.Empty(); return true;
}

FString AG1ReplayActor::GetReplayStatus()const
{
    TSharedRef<FJsonObject> J=MakeShared<FJsonObject>(); J->SetStringField(TEXT("representation"),TEXT("skeletal_mesh")); J->SetNumberField(TEXT("frames"),Frames); J->SetNumberField(TEXT("source_frame"),CurrentFrame); J->SetNumberField(TEXT("target_frame"),CurrentFrame); J->SetNumberField(TEXT("source_sample"),FMath::Lerp(CurrentSampleA,CurrentSampleB,CurrentBlendAlpha)); J->SetNumberField(TEXT("target_sample"),FMath::Lerp(CurrentSampleA,CurrentSampleB,CurrentBlendAlpha)); J->SetNumberField(TEXT("source_sample_a"),CurrentSampleA); J->SetNumberField(TEXT("source_sample_b"),CurrentSampleB); J->SetNumberField(TEXT("blend_alpha"),CurrentBlendAlpha); J->SetNumberField(TEXT("source_locomotion_forward_yaw_degrees"),GaitCalibration[0].ForwardYaw); J->SetNumberField(TEXT("target_locomotion_forward_yaw_degrees"),GaitCalibration[1].ForwardYaw); J->SetNumberField(TEXT("target_locomotion_axis_correction_degrees"),0.f); J->SetNumberField(TEXT("source_locomotion_phase_offset_seconds"),SourceLocomotionPhaseOffsetSeconds); J->SetNumberField(TEXT("target_locomotion_phase_offset_seconds"),TargetLocomotionPhaseOffsetSeconds); J->SetNumberField(TEXT("source_locomotion_phase_match_cost"),SourceLocomotionPhaseMatchCost); J->SetNumberField(TEXT("target_locomotion_phase_match_cost"),TargetLocomotionPhaseMatchCost); J->SetNumberField(TEXT("lower_body_locomotion_blend_alpha"),SourceLocomotionBlendAlpha); J->SetStringField(TEXT("error"),Error);
    J->SetNumberField(TEXT("source_locomotion_duration_seconds"),SourceLocomotionAnimation?SourceLocomotionAnimation->GetPlayLength():0.0);
    J->SetNumberField(TEXT("target_locomotion_duration_seconds"),TargetLocomotionAnimation?TargetLocomotionAnimation->GetPlayLength():0.0);
    J->SetBoolField(TEXT("source_visible"),SourceSkeletalMesh->IsVisible()); J->SetBoolField(TEXT("target_visible"),TargetSkeletalMesh->IsVisible()); J->SetBoolField(TEXT("ground_visible"),Ground->IsVisible());
    J->SetBoolField(TEXT("source_hidden_in_game"),SourceSkeletalMesh->bHiddenInGame);
    J->SetBoolField(TEXT("source_should_render"),SourceSkeletalMesh->ShouldRender());
    J->SetBoolField(TEXT("source_fixed_bounds"),SourceSkeletalMesh->bComponentUseFixedSkelBounds);
    J->SetBoolField(TEXT("source_hidden_in_scene_capture"),SourceSkeletalMesh->bHiddenInSceneCapture);
    J->SetBoolField(TEXT("source_scene_capture_only"),SourceSkeletalMesh->bVisibleInSceneCaptureOnly);
    J->SetStringField(TEXT("grasp_reference_track"), GraspReferenceTrack == 0 ? TEXT("source") : TEXT("target"));
    J->SetStringField(TEXT("source_mesh"),SourceSkeletalMesh->GetSkinnedAsset()?SourceSkeletalMesh->GetSkinnedAsset()->GetPathName():TEXT("")); J->SetStringField(TEXT("target_mesh"),TargetSkeletalMesh->GetSkinnedAsset()?TargetSkeletalMesh->GetSkinnedAsset()->GetPathName():TEXT(""));
    J->SetNumberField(TEXT("source_bones"),SourceSkeletalMesh->GetNumBones()); J->SetNumberField(TEXT("target_bones"),TargetSkeletalMesh->GetNumBones());
    // The Python backend also requests status before loading and after a
    // failed load. Preserve the error and metadata without resolving joints.
    if (!Cast<USkeletalMesh>(SourceSkeletalMesh->GetSkinnedAsset())
        || !Cast<USkeletalMesh>(TargetSkeletalMesh->GetSkinnedAsset()))
    {
        FString Status;
        FJsonSerializer::Serialize(J, TJsonWriterFactory<>::Create(&Status));
        return Status;
    }
    auto AddTransform=[&J](const TCHAR* Key,const FTransform& T){const FVector V=T.GetLocation(); const FQuat Q=T.GetRotation(); TArray<TSharedPtr<FJsonValue>> A; for(double N:{V.X,V.Y,V.Z,Q.X,Q.Y,Q.Z,Q.W})A.Add(MakeShared<FJsonValueNumber>(N)); J->SetArrayField(Key,A);};
    for (bool bSource : {true, false})
    {
        UPoseableMeshComponent* Mesh = bSource ? SourceSkeletalMesh : TargetSkeletalMesh;
        const FString Prefix = bSource ? TEXT("source_") : TEXT("target_");
        const auto AddJoint = [&](const FString& Key, FName Bone, ERelativeTransformSpace Space = RTS_World)
        {
            if (!Bone.IsNone()) AddTransform(*(Prefix + Key), Mesh->GetSocketTransform(Bone, Space));
        };
        const FReplayGripTrack& Grip = GripTracks[bSource ? 0 : 1];
        J->SetStringField(Prefix + TEXT("hand_orientation_mode"),
            bHasSourceGraspReference ? TEXT("source_semantic_per_frame") : TEXT("native"));
        for (const TCHAR* Landmark : {TEXT("pelvis"), TEXT("head"), TEXT("spine1"), TEXT("neck")})
            AddJoint(Landmark, ReplayLandmark(Mesh, Landmark));
        AddJoint(TEXT("torso"), ReplayLandmark(Mesh, TEXT("spine3")));
        for (bool bLeft : {true, false})
        {
            const FString Side = bLeft ? TEXT("left_") : TEXT("right_");
            const FReplayArmLandmarks Arm(Mesh, bLeft);
            const FHandContactState& Hand = bLeft ? Grip.LeftHandState : Grip.RightHandState;
            if (Hand.bHasSourceSemanticGrip)
                AddTransform(*(Prefix + Side + TEXT("source_grip_frame")),
                    FTransform(Hand.SourceSemanticGripInObject, FVector::ZeroVector));
            AddJoint(Side + TEXT("shoulder"), Arm.Base);
            AddJoint(Side + TEXT("solver_shoulder"), Arm.Base);
            AddJoint(Side + TEXT("ik_shoulder"), Arm.Shoulder);
            AddJoint(Side + TEXT("elbow"), Arm.Elbow);
            AddJoint(Side + TEXT("wrist"), Arm.Wrist);
            FQuat Palm;
            if (SemanticPalmFrame(Mesh, bLeft, Palm))
                AddTransform(*(Prefix + Side + TEXT("palm_frame")), FTransform(GetActorQuat()*Palm,
                    Mesh->GetSocketTransform(Arm.Wrist, RTS_World).GetLocation()));
            AddJoint(Side + TEXT("hip"), ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("hip"))));
            AddJoint(Side + TEXT("knee"), ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("knee"))));
            const FName Ankle = ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("ankle")));
            AddJoint(Side + TEXT("ankle"), Ankle);
            AddJoint(Side + TEXT("ankle_mesh_local"), Ankle, RTS_Component);
        }
    }
    if (TargetSkeletalMesh->DoesSocketExist(TEXT("d435_link")))
    {
        AddTransform(TEXT("target_d435"), TargetSkeletalMesh->GetSocketTransform(TEXT("d435_link"), RTS_World));
        AddTransform(TEXT("target_d435_actor"), TargetSkeletalMesh->GetSocketTransform(TEXT("d435_link"), RTS_Actor));
    }
    const int32 TorsoIndex=TargetSkeletalMesh->GetBoneIndex(ReplayLandmark(TargetSkeletalMesh,TEXT("reach_torso")));
    if(GripTracks[1].bTorsoAuthoredValid&&TargetSkeletalMesh->BoneSpaceTransforms.IsValidIndex(TorsoIndex))
    {
        const FQuat Correction=(TargetSkeletalMesh->BoneSpaceTransforms[TorsoIndex].GetRotation()
            *GripTracks[1].TorsoAuthoredLocalRotation.Inverse()).GetNormalized();
        J->SetNumberField(TEXT("target_torso_correction_step_degrees"),
            FMath::RadiansToDegrees(GripTracks[1].PreviousTorsoCorrection.AngularDistance(Correction)));
    }
    for(const bool bLeft:{true,false})
    {
        const FReplayArmLandmarks Arm(TargetSkeletalMesh, bLeft);
        const FVector Native=GripTracks[1].ForearmInWrist[bLeft?0:1];
        if (Arm.Wrist.IsNone() || Arm.Elbow.IsNone() || Native.IsNearlyZero()) continue;
        const FTransform Palm=TargetSkeletalMesh->GetSocketTransform(Arm.Wrist,RTS_Component);
        const FVector Forearm=(Palm.GetLocation()-TargetSkeletalMesh->GetSocketTransform(
            Arm.Elbow,RTS_Component).GetLocation()).GetSafeNormal();
        J->SetNumberField(bLeft?TEXT("target_left_wrist_extra_bend_degrees"):TEXT("target_right_wrist_extra_bend_degrees"),
            FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FVector::DotProduct(
                Forearm,Palm.GetRotation().RotateVector(Native)),-1.0,1.0))));
    }
    auto AddVector=[&J](const TCHAR* Key,const FVector& V){TArray<TSharedPtr<FJsonValue>> A; for(double N:{V.X,V.Y,V.Z})A.Add(MakeShared<FJsonValueNumber>(N)); J->SetArrayField(Key,A);};
    AddVector(TEXT("source_bounds_origin"),SourceSkeletalMesh->Bounds.Origin);
    AddVector(TEXT("source_bounds_extent"),SourceSkeletalMesh->Bounds.BoxExtent);
    AddVector(TEXT("source_calibration_offset"),SourceCalibrationOffset);
    AddVector(TEXT("source_root_reach_offset_actor"),
        SourceSkeletalMesh->GetRelativeLocation()-SourceBaseRelativeLocation);
    AddVector(TEXT("source_navigation_root_offset_actor"),
        SourceNavigationRootOffset);
    for (int32 Track=0; Track<2; ++Track)
    {
        const auto& Support = PickupSupport[Track];
        const FString Prefix = Track==0 ? TEXT("source_pickup_") : TEXT("target_pickup_");
        J->SetBoolField(Prefix+TEXT("foot_plant_captured"),Support.bCaptured);
        J->SetBoolField(Prefix+TEXT("foot_plant_released"),Support.bReleased);
        J->SetBoolField(Prefix+TEXT("foot_plant_active"),Support.bActive);
        J->SetNumberField(Prefix+TEXT("foot_plant_release_alpha"),Support.ReleaseAlpha);
        for (int32 Side=0; Side<2; ++Side)
        {
            const FString Foot = Prefix + (Side==0 ? TEXT("left_") : TEXT("right_"));
            AddVector(*(Foot+TEXT("ankle_anchor_world")),Support.AnchorWorld[Side].GetLocation());
            J->SetBoolField(Foot+TEXT("stationary"),Support.bStationary[Side]);
            J->SetNumberField(Foot+TEXT("foot_plant_error_cm"),Support.ErrorCm[Side]);
        }
    }
    // Retained for status consumers of the retired source-only stance adjustment.
    AddVector(TEXT("source_arm_comfort_offset_actor"),
        FVector::ZeroVector);
    J->SetNumberField(TEXT("source_left_arm_comfort_deficit_cm"),
        0.0);
    J->SetNumberField(TEXT("source_right_arm_comfort_deficit_cm"),
        0.0);
    AddVector(TEXT("target_root_reach_offset_actor"),
        TargetSkeletalMesh->GetRelativeLocation()-TargetBaseRelativeLocation);
    AddVector(TEXT("target_navigation_root_offset_actor"),
        TargetNavigationRootOffset);
    J->SetNumberField(TEXT("target_torso_reach_deviation_degrees"),
        GripTracks[1].TorsoReachDeviationDegrees);
    J->SetNumberField(TEXT("target_torso_object_clearance_cm"),
        GripTracks[1].TorsoObjectClearanceCm);
    AddVector(TEXT("task_object_offset"),TaskObjectOffset);
    AddVector(TEXT("task_object_scale_from_source"),TaskObjectScaleFromSource);
    AddVector(TEXT("target_task_object_scale_from_source"),
        TargetTaskObjectScaleFromSource);
    J->SetBoolField(TEXT("task_object_hand_driven"),bHandDrivenObject);
    if(bContinuousInteractionGrasp)
    {
        for(int32 Rig=0;Rig<2;++Rig)
        {
            UPoseableMeshComponent* Mesh=Rig==0?SourceSkeletalMesh:TargetSkeletalMesh;
            const auto& Base=InteractionAuthoredLocalPose[Rig];
            double MaximumTranslationChange=0.0;
            for(int32 Bone=0;Bone<Base.Num();++Bone)
            {
                const FName Name=Mesh->GetBoneName(Bone);
                if(Name==TEXT("root")||Name==TEXT("pelvis")||Mesh->GetParentBone(Name)==NAME_None)continue;
                MaximumTranslationChange=FMath::Max(MaximumTranslationChange,
                    FVector::Distance(Base[Bone].GetLocation(),Mesh->BoneSpaceTransforms[Bone].GetLocation()));
            }
            J->SetNumberField(Rig==0?TEXT("source_anatomical_translation_change_cm"):TEXT("target_anatomical_translation_change_cm"),MaximumTranslationChange);
        }
    }
    FString HandPolicy=TEXT("native_replay");
    if(bHandDrivenObject)HandPolicy=TEXT("carry_grasp_v1");
    if(bContinuousInteractionGrasp)HandPolicy=TEXT("interaction_grasp_v2");
    if(bPreserveTaskAuthoredPose)HandPolicy=TEXT("authored_animation_v1");
    if(bGroundedObjectInteraction&&bHandDrivenObject)HandPolicy=TEXT("ground_contact_position_v1");
    if(bObjectRelativePose)HandPolicy=TEXT("object_relative_pose_v2");
    J->SetStringField(TEXT("task_hand_pose_policy"),HandPolicy);
    J->SetBoolField(TEXT("object_relative_pose_applied"),bObjectRelativePoseApplied);
    J->SetBoolField(TEXT("grounded_object_interaction"),bGroundedObjectInteraction);
    J->SetBoolField(TEXT("target_mesh_component_visible"),
        TargetSkeletalMesh&&TargetSkeletalMesh->IsVisible());
    J->SetBoolField(TEXT("target_left_hand_anchor_active"),
        GripTracks[1].LeftHandState.bHasObjectAnchor);
    J->SetBoolField(TEXT("target_right_hand_anchor_active"),
        GripTracks[1].RightHandState.bHasObjectAnchor);
    J->SetNumberField(TEXT("grip_full_sample"),GripFullSample);
    J->SetNumberField(TEXT("grip_release_start_sample"),
        GripReleaseStartSample);
    J->SetNumberField(TEXT("grip_release_end_sample"),GripReleaseEndSample);
    J->SetBoolField(TEXT("source_grip_contact_started"),
        bSourceGripContactStarted);
    J->SetNumberField(TEXT("source_grip_contact_sample"),
        SourceGripContactSample);
    TArray<TSharedPtr<FJsonValue>> ObjectLatchStates;
    ObjectLatchStates.Reserve(TaskObjectLatchStates.Num());
    const double ReplaySample=FMath::Lerp(static_cast<double>(CurrentSampleA),
        static_cast<double>(CurrentSampleB),static_cast<double>(CurrentBlendAlpha));
    for(int32 I=0;I<TaskObjectLatchStates.Num();++I)
    {
        const FTaskObjectLatchState& Latch=TaskObjectLatchStates[I];
        TSharedPtr<FJsonObject> State=MakeShared<FJsonObject>();
        State->SetStringField(TEXT("role"),ObjectRoles.IsValidIndex(I)
            ?ObjectRoles[I]:FString());
        State->SetBoolField(TEXT("initialized"),Latch.bInitialized);
        State->SetBoolField(TEXT("has_authored_reference"),
            Latch.bHasAuthoredReference);
        State->SetBoolField(TEXT("authored_object_motion_active"),
            Latch.bAuthoredObjectMotionActive);
        State->SetNumberField(TEXT("authored_displacement_cm"),
            Latch.AuthoredDisplacementCm);
        State->SetNumberField(TEXT("authored_turn_degrees"),
            Latch.AuthoredTurnDegrees);
        State->SetNumberField(TEXT("authored_motion_start_sample"),
            Latch.AuthoredMotionStartSample);
        State->SetNumberField(TEXT("authored_motion_stop_sample"),
            Latch.AuthoredMotionStopSample);
        State->SetNumberField(TEXT("temporal_grip_alpha"),
            Latch.TemporalGripAlpha);
        if(bHandDrivenObject&&!bContinuousInteractionGrasp)
        {
            // Profiled rigs use the nominal clock and run their own approach.
            // The native solver's earlier conditioning is local to that solve.
            State->SetNumberField(TEXT("nominal_grip_alpha"),
                GetTemporalGripAlpha(Latch,ReplaySample));
        }
        State->SetNumberField(TEXT("hand_ownership_alpha"),
            Latch.HandOwnershipAlpha);
        State->SetNumberField(TEXT("effective_hand_ownership_alpha"),
            GetObjectHandOwnershipAlpha(Latch,ReplaySample));
        State->SetNumberField(TEXT("carry_body_weight"),CarriedBodyWeight(Latch,ReplaySample));
        State->SetBoolField(TEXT("carry_inherits_displayed_anchor"),
            Latch.DisplayedCarryAnchor.IsSet()&&Latch.CarryOffsetFromBody.IsSet());
        State->SetBoolField(TEXT("hand_drive_acquired"),
            Latch.bWasHandDriven);
        ObjectLatchStates.Add(MakeShared<FJsonValueObject>(State));
    }
    J->SetArrayField(TEXT("task_object_latches"),ObjectLatchStates);
    J->SetNumberField(TEXT("source_object_hand_drive_alpha"),
        GripTracks[0].ObjectHandDriveAlpha);
    J->SetNumberField(TEXT("target_object_hand_drive_alpha"),
        GripTracks[1].ObjectHandDriveAlpha);
    J->SetNumberField(TEXT("source_object_hand_drive_error_cm"),
        GripTracks[0].ObjectHandDriveErrorCm);
    J->SetNumberField(TEXT("target_object_hand_drive_error_cm"),
        GripTracks[1].ObjectHandDriveErrorCm);
    auto AddHandObjectAnchor=[&J](const TCHAR* Key,
        const FHandContactState& State)
    {
        if(State.bHasObjectAnchor)
        {
            TArray<TSharedPtr<FJsonValue>> Values;
            for(double Value:{State.ObjectAnchorLocal.X,
                    State.ObjectAnchorLocal.Y,State.ObjectAnchorLocal.Z})
                Values.Add(MakeShared<FJsonValueNumber>(Value));
            J->SetArrayField(Key,Values);
        }
    };
    AddHandObjectAnchor(TEXT("source_left_object_anchor_local"),
        GripTracks[0].LeftHandState);
    AddHandObjectAnchor(TEXT("source_right_object_anchor_local"),
        GripTracks[0].RightHandState);
    AddHandObjectAnchor(TEXT("target_left_object_anchor_local"),
        GripTracks[1].LeftHandState);
    AddHandObjectAnchor(TEXT("target_right_object_anchor_local"),
        GripTracks[1].RightHandState);
    auto AddHandSurfaceVertex=[&J](const TCHAR* Key,
        const FHandContactState& State)
    {
        J->SetNumberField(Key,State.bHasSurfaceVertex
            ?State.SurfaceVertexIndex:-1);
    };
    AddHandSurfaceVertex(TEXT("source_left_surface_vertex_index"),
        GripTracks[0].LeftHandState);
    AddHandSurfaceVertex(TEXT("source_right_surface_vertex_index"),
        GripTracks[0].RightHandState);
    AddHandSurfaceVertex(TEXT("target_left_surface_vertex_index"),
        GripTracks[1].LeftHandState);
    AddHandSurfaceVertex(TEXT("target_right_surface_vertex_index"),
        GripTracks[1].RightHandState);
    J->SetNumberField(TEXT("source_left_hand_surface_vertex_count"),
        SourceHandSurfaceCache.LeftVertexIndices.Num());
    J->SetNumberField(TEXT("source_right_hand_surface_vertex_count"),
        SourceHandSurfaceCache.RightVertexIndices.Num());
    J->SetNumberField(TEXT("target_left_hand_surface_vertex_count"),
        TargetHandSurfaceCache.LeftVertexIndices.Num());
    J->SetNumberField(TEXT("target_right_hand_surface_vertex_count"),
        TargetHandSurfaceCache.RightVertexIndices.Num());
    J->SetNumberField(TEXT("source_left_hand_contact_error_cm"),GripTracks[0].LeftHandContactErrorCm);
    J->SetNumberField(TEXT("source_right_hand_contact_error_cm"),GripTracks[0].RightHandContactErrorCm);
    J->SetNumberField(TEXT("target_left_hand_contact_error_cm"),GripTracks[1].LeftHandContactErrorCm);
    J->SetNumberField(TEXT("target_right_hand_contact_error_cm"),GripTracks[1].RightHandContactErrorCm);
    J->SetNumberField(TEXT("source_left_hand_surface_distance_cm"),GripTracks[0].LeftHandSurfaceDistanceCm);
    J->SetNumberField(TEXT("source_right_hand_surface_distance_cm"),GripTracks[0].RightHandSurfaceDistanceCm);
    J->SetNumberField(TEXT("target_left_hand_surface_distance_cm"),GripTracks[1].LeftHandSurfaceDistanceCm);
    J->SetNumberField(TEXT("target_right_hand_surface_distance_cm"),GripTracks[1].RightHandSurfaceDistanceCm);
    J->SetNumberField(TEXT("source_left_hand_contact_alpha"),GripTracks[0].LeftHandContactAlpha);
    J->SetNumberField(TEXT("source_right_hand_contact_alpha"),GripTracks[0].RightHandContactAlpha);
    J->SetNumberField(TEXT("target_left_hand_contact_alpha"),GripTracks[1].LeftHandContactAlpha);
    J->SetNumberField(TEXT("target_right_hand_contact_alpha"),GripTracks[1].RightHandContactAlpha);
    J->SetNumberField(TEXT("source_left_elbow_pole_alignment"),GripTracks[0].LeftElbowPoleAlignment);
    J->SetNumberField(TEXT("source_right_elbow_pole_alignment"),GripTracks[0].RightElbowPoleAlignment);
    J->SetNumberField(TEXT("target_left_elbow_pole_alignment"),GripTracks[1].LeftElbowPoleAlignment);
    J->SetNumberField(TEXT("target_right_elbow_pole_alignment"),GripTracks[1].RightElbowPoleAlignment);
    auto AddElbowConstraint=[&J](const TCHAR* Prefix,UPoseableMeshComponent* Mesh,
        const FName Shoulder,const FName Elbow,const FName Wrist,const FName OtherShoulder)
    {
        if (Shoulder.IsNone() || Elbow.IsNone() || Wrist.IsNone() || OtherShoulder.IsNone()) return;
        const FVector S=Mesh->GetSocketTransform(Shoulder,RTS_Component).GetLocation();
        const FVector E=Mesh->GetSocketTransform(Elbow,RTS_Component).GetLocation();
        const FVector W=Mesh->GetSocketTransform(Wrist,RTS_Component).GetLocation();
        const FVector O=Mesh->GetSocketTransform(OtherShoulder,RTS_Component).GetLocation();
        const FVector Upper=(E-S).GetSafeNormal();
        const FVector Lower=(W-E).GetSafeNormal();
        const double BendDegrees=FMath::RadiansToDegrees(FMath::Acos(
            FMath::Clamp(FVector::DotProduct(Upper,Lower),-1.0,1.0)));
        const FVector Axis=(W-S).GetSafeNormal();
        FVector Pole=E-S-Axis*FVector::DotProduct(E-S,Axis);
        FVector Outward=S-O-Axis*FVector::DotProduct(S-O,Axis);
        const double OutwardDot=(Pole.IsNearlyZero()||Outward.IsNearlyZero())
            ?0.0:FVector::DotProduct(Pole.GetSafeNormal(),Outward.GetSafeNormal());
        J->SetNumberField(FString::Printf(TEXT("%s_elbow_flexion_degrees"),Prefix),BendDegrees);
        J->SetNumberField(FString::Printf(TEXT("%s_elbow_outward_dot"),Prefix),OutwardDot);
    };
    for (bool bSource : {true, false})
    {
        UPoseableMeshComponent* Mesh = bSource ? SourceSkeletalMesh : TargetSkeletalMesh;
        const FReplayArmLandmarks Left(Mesh, true), Right(Mesh, false);
        const auto& Grip=GripTracks[bSource?0:1];
        AddElbowConstraint(bSource ? TEXT("source_left") : TEXT("target_left"), Mesh, Left.Shoulder, Left.Elbow, Left.Wrist, Right.Shoulder);
        AddElbowConstraint(bSource ? TEXT("source_right") : TEXT("target_right"), Mesh, Right.Shoulder, Right.Elbow, Right.Wrist, Left.Shoulder);
        for(int32 Index=0;Index<4;++Index)
        {
            const auto& Limit=Grip.HingeLimits[Index];
            FReplayHingeSample Sample;
            if(Limit.Native.IsSet())Sample.SignedDegrees=Limit.ReadNativeFlexion(Mesh);
            else if(!Sample.Read(Mesh,ResolveReplayHinge(Mesh,Index),Limit.AxisInParent))continue;
            const FString Key=FString::Printf(TEXT("%s_%s_%s"),bSource?TEXT("source"):TEXT("target"),
                Index%2==0?TEXT("left"):TEXT("right"),Index<2?TEXT("elbow"):TEXT("knee"));
            J->SetNumberField(Key+TEXT("_signed_flexion_degrees"),Sample.SignedDegrees);
            J->SetNumberField(Key+TEXT("_limit_excess_degrees"),
                FMath::Max3(Limit.MinimumDegrees-Sample.SignedDegrees,Sample.SignedDegrees-Limit.MaximumDegrees,0.));
            if(Limit.PreviousFlexion.IsSet())
                J->SetNumberField(Key+TEXT("_flexion_step_degrees"),
                    FMath::Abs(Sample.SignedDegrees-Limit.PreviousFlexion.GetValue()));
        }
    }
    // Measure final material-point closure directly from the displayed object
    // and wrist transforms. The hand-drive fit residual is a pre-IK pose-prior
    // mismatch, which can be nonzero for a wider replacement box even when
    // both final palms exactly contact their rigid anchors.
    for(int32 I=0;I<ObjectParts.Num();++I)
    {
        const bool bSource=ObjectRoles[I].Equals(TEXT("source_object"),ESearchCase::IgnoreCase);
        const bool bTarget=ObjectRoles[I].Equals(TEXT("target_object"),ESearchCase::IgnoreCase);
        if(!bSource&&!bTarget)continue;
        UPoseableMeshComponent* Mesh=bSource?SourceSkeletalMesh:TargetSkeletalMesh;
        const TCHAR* Prefix=bSource?TEXT("source"):TEXT("target");
        // Point closure does not establish that the rest of a palm/fingers is
        // outside the prop. Audit every hand vertex against the displayed box
        // after all pose/grounding corrections, independently of the IK proxy.
        // Explicitly report the geometry: an oriented bounding box is suitable
        // for the current cuboid tasks, not a general concave-mesh SDF.
        const bool bAuditSurface=bGroundedObjectInteraction&&Mesh->IsVisible();
        const FSkeletalMeshRenderData* SurfaceData=Mesh->GetSkeletalMeshRenderData();
        FSkinWeightVertexBuffer* SurfaceWeights=Mesh->GetSkinWeightBuffer(0);
        TArray<FMatrix44f> SurfaceMatrices;
        if(bAuditSurface)Mesh->CacheRefToLocalMatrices(SurfaceMatrices);
        for(int32 Side=0;Side<2;++Side)
        {
            const bool bLeft=Side==0;
            const FHandContactState& Hand=bSource
                ?(bLeft?GripTracks[0].LeftHandState:GripTracks[0].RightHandState)
                :(bLeft?GripTracks[1].LeftHandState:GripTracks[1].RightHandState);
            const FName Wrist=ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("wrist")));
            const FString Key=FString::Printf(TEXT("%s_%s_grasp_closure"),
                Prefix,bLeft?TEXT("left"):TEXT("right"));
            if(bAuditSurface)
            {
                const FString SurfaceKey=FString::Printf(TEXT("%s_%s_hand_surface"),
                    Prefix,bLeft?TEXT("left"):TEXT("right"));
                const FHandSurfaceVertexCache& Cache=bSource
                    ?SourceHandSurfaceCache:TargetHandSurfaceCache;
                const TArray<int32>& Vertices=bLeft
                    ?Cache.LeftVertexIndices:Cache.RightVertexIndices;
                const bool bAvailable=SurfaceData&&!SurfaceData->LODRenderData.IsEmpty()
                    &&SurfaceWeights&&!Vertices.IsEmpty();
                J->SetBoolField(SurfaceKey+TEXT("_available"),bAvailable);
                J->SetStringField(SurfaceKey+TEXT("_geometry"),TEXT("displayed_object_oriented_box"));
                if(bAvailable)
                {
                    double MinimumDistance=TNumericLimits<double>::Max();
                    double ThumbDistance=TNumericLimits<double>::Max();
                    double PalmDistance=TNumericLimits<double>::Max();
                    double OtherDistance=TNumericLimits<double>::Max();
                    const auto& Thumb=bLeft?Cache.LeftThumbVertexIndices:Cache.RightThumbVertexIndices;
                    const auto& Palm=bLeft?Cache.LeftPalmPatchIndices:Cache.RightPalmPatchIndices;
                    const TCHAR* WorstRegion=TEXT("other_hand");
                    int32 PenetratingVertices=0;
                    FVector WorstWorld=FVector::ZeroVector;
                    const FVector Half=ObjectLocalHalfExtents[I];
                    for(const int32 Vertex:Vertices)
                    {
                        const FVector World=Mesh->GetComponentTransform().TransformPosition(
                            FVector(USkinnedMeshComponent::GetSkinnedVertexPosition(
                                Mesh,Vertex,SurfaceData->LODRenderData[0],
                                *SurfaceWeights,SurfaceMatrices)));
                        const FVector Local=ObjectParts[I]->GetComponentTransform()
                            .InverseTransformPosition(World)-ObjectLocalCenters[I];
                        const FVector D=Local.GetAbs()-Half;
                        const FVector Outside(FMath::Max(D.X,0.0),
                            FMath::Max(D.Y,0.0),FMath::Max(D.Z,0.0));
                        const double Distance=Outside.Size()
                            +FMath::Min(FMath::Max3(D.X,D.Y,D.Z),0.0);
                        const bool bThumb=Thumb.Contains(Vertex);
                        const bool bPalm=Palm.Contains(Vertex);
                        double& RegionDistance=bThumb?ThumbDistance:(bPalm?PalmDistance:OtherDistance);
                        RegionDistance=FMath::Min(RegionDistance,Distance);
                        if(Distance<-0.05)++PenetratingVertices;
                        if(Distance<MinimumDistance)
                        {
                            MinimumDistance=Distance;
                            WorstWorld=World;
                            WorstRegion=bThumb?TEXT("thumb"):(bPalm?TEXT("palm_core"):TEXT("other_hand"));
                        }
                    }
                    J->SetNumberField(SurfaceKey+TEXT("_vertex_count"),Vertices.Num());
                    J->SetNumberField(SurfaceKey+TEXT("_min_signed_distance_cm"),MinimumDistance);
                    J->SetNumberField(SurfaceKey+TEXT("_penetrating_vertices"),PenetratingVertices);
                    J->SetStringField(SurfaceKey+TEXT("_worst_region"),WorstRegion);
                    if(ThumbDistance<TNumericLimits<double>::Max())
                        J->SetNumberField(SurfaceKey+TEXT("_thumb_min_signed_cm"),ThumbDistance);
                    if(PalmDistance<TNumericLimits<double>::Max())
                        J->SetNumberField(SurfaceKey+TEXT("_palm_core_min_signed_cm"),PalmDistance);
                    if(OtherDistance<TNumericLimits<double>::Max())
                        J->SetNumberField(SurfaceKey+TEXT("_other_hand_min_signed_cm"),OtherDistance);
                    AddVector(*(SurfaceKey+TEXT("_worst_world")),WorstWorld);
                }
            }
            const bool bActive=!Wrist.IsNone()&&Hand.bHasObjectAnchor&&Hand.bHasWristToContactLocal
                &&TaskObjectLatchStates.IsValidIndex(I)
                &&TaskObjectLatchStates[I].TemporalGripAlpha>=0.99;
            J->SetBoolField(Key+TEXT("_active"),bActive);
            J->SetStringField(Key+TEXT("_measurement"),Hand.bHasSurfaceVertex
                ?TEXT("skinned_material_vertex"):TEXT("wrist_local_proxy"));
            if(bActive)
            {
                const FTransform W=Mesh->GetSocketTransform(Wrist,RTS_World);
                FVector Actual=W.GetLocation()+W.GetRotation().RotateVector(Hand.WristToContactLocal);
                if(Hand.bHasSurfaceVertex)
                {
                    // Independent final measurement of the rendered material
                    // vertex, including distal wrist/finger articulation.
                    const FSkeletalMeshRenderData* Data=Mesh->GetSkeletalMeshRenderData();
                    FSkinWeightVertexBuffer* Weights=Mesh->GetSkinWeightBuffer(0);
                    if(Data&&!Data->LODRenderData.IsEmpty()&&Weights)
                    {
                        const FVector ActualVertex=Mesh->GetComponentTransform().TransformPosition(
                            FVector(USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,
                                Hand.SurfaceVertexIndex,Data->LODRenderData[0],*Weights)));
                        J->SetNumberField(Key+TEXT("_proxy_error_cm"),FVector::Distance(Actual,ActualVertex));
                        Actual=ActualVertex;
                    }
                    else
                    {
                        J->SetStringField(Key+TEXT("_measurement"),TEXT("unavailable"));
                        J->SetField(Key+TEXT("_error_cm"),MakeShared<FJsonValueNull>());
                        continue;
                    }
                }
                const FVector Anchor=ObjectParts[I]->GetComponentTransform().TransformPosition(Hand.ObjectAnchorLocal);
                J->SetNumberField(Key+TEXT("_error_cm"),FVector::Distance(Actual,Anchor));
                AddVector(*(Key+TEXT("_contact_world")),Actual);
                AddVector(*(Key+TEXT("_anchor_world")),Anchor);
            }
        }
    }
    AddVector(TEXT("source_left_hand_contact_error_actor"),GripTracks[0].LeftHandContactErrorActor);
    AddVector(TEXT("source_right_hand_contact_error_actor"),GripTracks[0].RightHandContactErrorActor);
    AddVector(TEXT("target_left_hand_contact_error_actor"),GripTracks[1].LeftHandContactErrorActor);
    AddVector(TEXT("target_right_hand_contact_error_actor"),GripTracks[1].RightHandContactErrorActor);
    AddVector(TEXT("source_left_hand_desired_contact_actor"),GripTracks[0].LeftHandDesiredContactActor);
    AddVector(TEXT("source_right_hand_desired_contact_actor"),GripTracks[0].RightHandDesiredContactActor);
    AddVector(TEXT("target_left_hand_desired_contact_actor"),GripTracks[1].LeftHandDesiredContactActor);
    AddVector(TEXT("target_right_hand_desired_contact_actor"),GripTracks[1].RightHandDesiredContactActor);
    AddVector(TEXT("source_left_wrist_to_contact_actor"),GripTracks[0].LeftWristToContactActor);
    AddVector(TEXT("source_right_wrist_to_contact_actor"),GripTracks[0].RightWristToContactActor);
    AddVector(TEXT("target_left_wrist_to_contact_actor"),GripTracks[1].LeftWristToContactActor);
    AddVector(TEXT("target_right_wrist_to_contact_actor"),GripTracks[1].RightWristToContactActor);
    TArray<TSharedPtr<FJsonValue>> MountPoses,MountBindings;
    for (int32 I = 0; I < CameraBindings.Num(); ++I)
    {
        USceneComponent* Mount = CameraMounts[I];
        // Public contract remains actor-relative even for bone-bound mounts.
        const FTransform T=Mount->GetComponentTransform().GetRelativeTransform(GetActorTransform());
        const FVector V=T.GetLocation(); const FQuat Q=T.GetRotation();
        TArray<TSharedPtr<FJsonValue>> A; for(double N:{V.X,V.Y,V.Z,Q.X,Q.Y,Q.Z,Q.W})A.Add(MakeShared<FJsonValueNumber>(N));
        MountPoses.Add(MakeShared<FJsonValueArray>(A));
        TSharedPtr<FJsonObject> Binding=MakeShared<FJsonObject>();
        Binding->SetStringField(TEXT("track"),CameraMountNames[I]);
        if (CameraBindings[I].Side != INDEX_NONE)
            Binding->SetStringField(TEXT("embodiment"), TrackIdentities[CameraBindings[I].Side]);
        Binding->SetStringField(TEXT("parent"),GetNameSafe(Mount->GetAttachParent()));
        Binding->SetStringField(TEXT("socket"),Mount->GetAttachSocketName().ToString());
        const auto TransformArray = [](const FTransform& Transform)
        {
            const FVector P = Transform.GetLocation(), S = Transform.GetScale3D();
            const FQuat R = Transform.GetRotation();
            TArray<TSharedPtr<FJsonValue>> Values;
            for (double N : {P.X,P.Y,P.Z,R.X,R.Y,R.Z,R.W,S.X,S.Y,S.Z})
                Values.Add(MakeShared<FJsonValueNumber>(N));
            return Values;
        };
        Binding->SetArrayField(TEXT("local_transform"),TransformArray(Mount->GetRelativeTransform()));
        const FReplayCameraBinding& Camera = CameraBindings[I];
        if (Camera.Side != INDEX_NONE && !Camera.Bone.IsNone())
        {
            auto* Mesh = Camera.Side ? TargetSkeletalMesh : SourceSkeletalMesh;
            Binding->SetStringField(TEXT("anchor"), Camera.Bone.ToString());
            Binding->SetArrayField(TEXT("anchor_actor"), TransformArray(Mesh->GetSocketTransform(Camera.Bone, RTS_Actor)));
            if (Camera.View == TEXT("third_person") && (bGroundedObjectInteraction || bObjectRelativePose))
                Binding->SetArrayField(TEXT("bind_anchor_actor"), TransformArray(Camera.AnchorAtBind));
        }
        MountBindings.Add(MakeShared<FJsonValueObject>(Binding));
    }
    J->SetArrayField(TEXT("camera_mount_relative_poses"),MountPoses);
    J->SetArrayField(TEXT("camera_mount_bindings"),MountBindings);
    J->SetNumberField(TEXT("camera_binding_version"),2);
    J->SetStringField(TEXT("third_person_mount_frame"),(bGroundedObjectInteraction||bObjectRelativePose)
        ?TEXT("bone_bound_body_v1"):TEXT("exported_camera_track"));
    TArray<TSharedPtr<FJsonValue>> Roles; TArray<TSharedPtr<FJsonValue>> Poses;
    for(int32 I=0;I<ObjectParts.Num();++I)if(ObjectParts[I]->IsVisible())Roles.Add(MakeShared<FJsonValueString>(ObjectRoles[I]));
    for(UProceduralMeshComponent* Part:ObjectParts){const FVector V=Part->GetComponentLocation(); const FQuat Q=Part->GetComponentQuat(); TArray<TSharedPtr<FJsonValue>> A; for(double N:{V.X,V.Y,V.Z,Q.X,Q.Y,Q.Z,Q.W})A.Add(MakeShared<FJsonValueNumber>(N)); Poses.Add(MakeShared<FJsonValueArray>(A));}
    J->SetArrayField(TEXT("visible_part_roles"),Roles); J->SetArrayField(TEXT("object_poses"),Poses);
    AppendGroundedPalmContactStatus(J);
    FString Out; FJsonSerializer::Serialize(J,TJsonWriterFactory<>::Create(&Out)); return Out;
}

void AG1ReplayActor::FinalizeInteractionGraspPose(UPoseableMeshComponent* Mesh)
{
    if(!bContinuousInteractionGrasp)return;
    const int32 Rig=Mesh==SourceSkeletalMesh?0:1;
    const auto& Base=InteractionAuthoredLocalPose[Rig];
    auto& Previous=InteractionPreviousFinalPose[Rig];
    const USkeletalMesh* Asset=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    if (!Asset || Base.Num()!=Mesh->BoneSpaceTransforms.Num()) return;
    const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
    TArray<int8> ArmSide;
    ArmSide.Init(-1,Base.Num());
    const int32 Torso=Ref.FindBoneIndex(ReplayLandmark(Mesh,TEXT("reach_torso")));
    for (const bool bLeft : {true,false})
    {
        const FReplayArmLandmarks Arm(Mesh,bLeft);
        const int32 Wrist=Ref.FindBoneIndex(Arm.Wrist);
        int32 Proximal=Ref.FindBoneIndex(ReplayLandmark(Mesh,HumanoidRig::SidedRole(bLeft,TEXT("collar"))));
        if (Wrist==INDEX_NONE) continue;
        if (Proximal==INDEX_NONE || !Ref.BoneIsChildOf(Wrist,Proximal)) Proximal=Ref.FindBoneIndex(Arm.Base);
        if (Wrist==INDEX_NONE || Proximal==INDEX_NONE || !Ref.BoneIsChildOf(Wrist,Proximal)) continue;
        for (int32 Bone=Wrist; ArmSide.IsValidIndex(Bone); Bone=Ref.GetParentIndex(Bone))
        {
            ArmSide[Bone]=bLeft ? 0 : 1;
            if (Bone==Proximal) break;
        }
    }
    for(int32 Bone=0;Bone<Base.Num();++Bone)
    {
        if (Bone!=Torso && ArmSide[Bone]<0) continue;
        const double Alpha=Bone==Torso ? FMath::Max(GetInteractionHandAlpha(true),GetInteractionHandAlpha(false))
            : GetInteractionHandAlpha(ArmSide[Bone]==0);
        if(Alpha>=.99)continue; // A full grasp retains exact material closure.
        FQuat Final=FQuat::Slerp(Base[Bone].GetRotation(),Mesh->BoneSpaceTransforms[Bone].GetRotation(),Alpha).GetNormalized();
        if(Previous.IsValidIndex(Bone)&&!bInteractionFirstFrame)
        {
            const FQuat Prior=Previous[Bone].GetRotation();
            const double Step=Prior.AngularDistance(Final),Limit=FMath::DegreesToRadians(12.0);
            if(Step>Limit)Final=FQuat::Slerp(Prior,Final,Limit/Step).GetNormalized();
        }
        Mesh->BoneSpaceTransforms[Bone].SetRotation(Final);
    }
    Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
    auto& PreviousComponent=InteractionPreviousFinalComponentPose[Rig];
    for(int32 Bone=0;Bone<Base.Num();++Bone)
    {
        if(ArmSide[Bone]<0 || GetInteractionHandAlpha(ArmSide[Bone]==0)>=.99
            ||!PreviousComponent.IsValidIndex(Bone)||bInteractionFirstFrame)continue;
        const FQuat Current=Mesh->GetSocketTransform(Mesh->GetBoneName(Bone),RTS_Component).GetRotation();
        const FQuat Prior=PreviousComponent[Bone].GetRotation();
        const double Step=Prior.AngularDistance(Current),Limit=FMath::DegreesToRadians(8.0);
        if(Step>Limit)
        {
            const FQuat Limited=FQuat::Slerp(Prior,Current,Limit/Step).GetNormalized();
            const FQuat Parent=Mesh->GetSocketTransform(Mesh->GetParentBone(Mesh->GetBoneName(Bone)),RTS_Component).GetRotation();
            Mesh->BoneSpaceTransforms[Bone].SetRotation((Parent.Inverse()*Limited).GetNormalized());
            Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
        }
    }
    // The final acquisition/release blend also needs an anatomical angular
    // budget; two individually bounded world rotations can otherwise add up
    // to a larger elbow-flexion step. Full grasps remain untouched here.
    for(const bool bLeft:{true,false})
    {
        if(GetInteractionHandAlpha(bLeft)>=.99||bInteractionFirstFrame)continue;
        const FReplayArmLandmarks Arm(Mesh,bLeft);
        const FName Shoulder=Arm.Base, Elbow=Arm.Elbow, Wrist=Arm.Wrist;
        const int32 S=Mesh->GetBoneIndex(Shoulder),E=Mesh->GetBoneIndex(Elbow),W=Mesh->GetBoneIndex(Wrist);
        if(!PreviousComponent.IsValidIndex(S)||!PreviousComponent.IsValidIndex(E)||!PreviousComponent.IsValidIndex(W))continue;
        const auto Bend=[](const FVector& Upper,const FVector& Lower)
        {return FMath::Acos(FMath::Clamp(FVector::DotProduct(Upper.GetSafeNormal(),Lower.GetSafeNormal()),-1.0,1.0));};
        const double Prior=Bend(PreviousComponent[E].GetLocation()-PreviousComponent[S].GetLocation(),
            PreviousComponent[W].GetLocation()-PreviousComponent[E].GetLocation());
        FTransform ElbowCS=Mesh->GetSocketTransform(Elbow,RTS_Component);
        const FTransform WristCS=Mesh->GetSocketTransform(Wrist,RTS_Component);
        const FVector Upper=ElbowCS.GetLocation()-Mesh->GetSocketTransform(Shoulder,RTS_Component).GetLocation();
        const FVector Lower=WristCS.GetLocation()-ElbowCS.GetLocation();
        const double Current=Bend(Upper,Lower),Budget=FMath::DegreesToRadians(8.0);
        const double Limited=FMath::Clamp(Current,Prior-Budget,Prior+Budget);
        const FVector Axis=FVector::CrossProduct(Upper,Lower).GetSafeNormal();
        if(!Axis.IsNearlyZero()&&!FMath::IsNearlyEqual(Limited,Current,1.e-6))
        {
            const FQuat Rotation=(FQuat(Axis,Limited-Current)*ElbowCS.GetRotation()).GetNormalized();
            const FQuat Parent=Mesh->GetSocketTransform(Mesh->GetParentBone(Elbow),RTS_Component).GetRotation();
            Mesh->BoneSpaceTransforms[E].SetRotation((Parent.Inverse()*Rotation).GetNormalized());
            Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
            const FQuat WristParent=Mesh->GetSocketTransform(Mesh->GetParentBone(Wrist),RTS_Component).GetRotation();
            Mesh->BoneSpaceTransforms[W].SetRotation((WristParent.Inverse()*WristCS.GetRotation()).GetNormalized());
            Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
        }
    }
    Previous=Mesh->BoneSpaceTransforms;
    PreviousComponent.SetNum(Base.Num());
    for(int32 Bone=0;Bone<Base.Num();++Bone)
        PreviousComponent[Bone]=Mesh->GetSocketTransform(Mesh->GetBoneName(Bone),RTS_Component);
    const int32 ObjectIndex=ObjectRoles.IndexOfByKey(Rig==0?TEXT("source_object"):TEXT("target_object"));
    if(ObjectParts.IsValidIndex(ObjectIndex))
    {
        InteractionPreviousObjectPosition[Rig]=ObjectParts[ObjectIndex]->GetRelativeLocation()-TaskObjectOffset;
        bInteractionPreviousObjectValid[Rig]=true;
    }
}

FString AG1ReplayActor::UpdateReplayFootGrounding(bool bApplyCorrection, float DeltaSeconds)
{
    return ApplyArticulatedGrounding(true, bApplyCorrection, DeltaSeconds, INDEX_NONE);
}

bool AG1ReplayActor::ConfigureReplayArticulatedGrounding(const FString& Track, bool bEnableFootLock)
{
    if (Track != TEXT("source") && Track != TEXT("target")) return false;
    const bool bSource = Track == TEXT("source");
    const auto* Asset = Cast<USkeletalMesh>((bSource ? SourceSkeletalMesh : TargetSkeletalMesh)->GetSkinnedAsset());
    if (!Asset || !FReplayFootGrounding::Supports(*Asset)) return false;
    auto& Grounding = bSource ? SourceFootGrounding : TargetArticulatedFootGrounding;
    if (Grounding.bEnableFootLock != bEnableFootLock) Grounding = FReplayFootGrounding();
    Grounding.bEnableFootLock = bEnableFootLock;
    return true;
}

FString AG1ReplayActor::UpdateReplayArticulatedGrounding(const FString& Track, float DeltaSeconds, int32 SupportFoot)
{
    if (Track != TEXT("source") && Track != TEXT("target"))
        return TEXT("{\"error\":\"Unknown replay track\"}");
    return ApplyArticulatedGrounding(Track == TEXT("source"), true, DeltaSeconds, SupportFoot);
}

FString AG1ReplayActor::ApplyArticulatedGrounding(bool bSource, bool bApplyCorrection, float DeltaSeconds,
    int32 PreferredSupport, bool bSettleSwing, const FReplayCarryStep* SwingStep)
{
    TSharedRef<FJsonObject> Result=MakeShared<FJsonObject>();
    auto* Mesh = bSource ? SourceSkeletalMesh : TargetSkeletalMesh;
    auto* Other = bSource ? TargetSkeletalMesh : SourceSkeletalMesh;
    auto& Grounding = bSource ? SourceFootGrounding : TargetArticulatedFootGrounding;
    auto& Grip = GripTracks[bSource ? 0 : 1];
    if (Mesh->IsVisible() && !Other->IsVisible())
    {
        const bool bRouteTransport=bHandDrivenObject&&!bContinuousInteractionGrasp
            && (!bGroundedObjectInteraction||PreferredSupport!=INDEX_NONE);
        for (int32 Side=0; Side<2; ++Side)
        {
            const auto& Limit = Grip.HingeLimits[Side+2];
            Grounding.CarryKneeBounds[Side].Reset();
            if (bRouteTransport && !Limit.AxisInParent.IsNearlyZero())
                Grounding.CarryKneeBounds[Side] = Limit.FrameRange(FramesPerSecond);
        }
        const int32 Track=bSource ? 0 : 1;
        Result=Grounding.Evaluate(Mesh,bApplyCorrection,DeltaSeconds,ObjectParts.IsEmpty(),
            PreferredSupport,bRouteTransport,bRouteTransport&&bSettleSwing,bRouteTransport?SwingStep:nullptr,
            bHasCarryAuthoredAnkles[Track] ? CarryAuthoredAnkles[Track] : nullptr);
        Result->SetStringField(TEXT("solver"), TEXT("articulated_sole_grounding"));
        if (PreferredSupport == 0 || PreferredSupport == 1)
            Result->SetStringField(TEXT("planned_support"), PreferredSupport == 0 ? TEXT("left") : TEXT("right"));
        // Grounding may correct the body, but it must never move the authored
        // prop from a solved hand position. That would reintroduce the same
        // hand/object feedback loop after SetReplayBlend.
        Result->SetBoolField(TEXT("post_grounding_object_refit_applied"),false);
        Result->SetNumberField(TEXT("post_grounding_object_hand_drive_error_cm"),
            Grip.ObjectHandDriveErrorCm);
        if(bHandDrivenObject)
        {
            // Measure/close contacts after the final body solve, including
            // frames where the floor solver reports no correction. Fingers
            // remain authored; their actual skinned material point is used.
            const int32 PartIndex=ObjectRoles.IndexOfByKey(bSource ? TEXT("source_object") : TEXT("target_object"));
            if(ObjectParts.IsValidIndex(PartIndex)&&TaskObjectLatchStates.IsValidIndex(PartIndex))
            {
                FTransform Part=ObjectParts[PartIndex]->GetRelativeTransform();
                FTransform Object(Part.GetRotation(),Part.GetLocation()-TaskObjectOffset);
                const FTaskObjectLatchState& Latch=TaskObjectLatchStates[PartIndex];
                const double Alpha=Latch.TemporalGripAlpha;
                const double Sample=FMath::Lerp(static_cast<double>(CurrentSampleA),
                    static_cast<double>(CurrentSampleB),static_cast<double>(CurrentBlendAlpha));
                AlignCarriedTrunk(Mesh,PartIndex,Sample);
                const bool bRefineTorso=bContinuousInteractionGrasp
                    ||Sample<=Latch.AuthoredMotionStartSample+0.2*FramesPerSecond;
                if(!bGroundedObjectInteraction&&Sample>=Latch.AuthoredMotionStartSample&&Sample<=Latch.AuthoredMotionStopSample)
                {
                    const FVector PreviousObject=Object.GetLocation();
                    const bool bBodyFollows=FollowCarryingBody(Mesh,PartIndex,Sample,Object,false);
                    const bool bTerminalHold=bContinuousInteractionGrasp&&!InteractionContactWeights.IsEmpty()
                        &&FMath::Max(InteractionContactWeights.Last().X,InteractionContactWeights.Last().Y)>=0.99;
                    const double ProjectionAlpha=Alpha*((!bContinuousInteractionGrasp||bTerminalHold)
                        ?GetObjectHandOwnershipAlpha(Latch,Sample):1.0)
                        *(1.-CarriedBodyWeight(Latch,Sample));
                    FVector Delta=(ProjectHeldObjectToReach(Mesh,Object,true)-Object.GetLocation())*ProjectionAlpha;
                    if(!bContinuousInteractionGrasp)
                    {
                        // The authored prop has only just left its support at pickup.
                        // Limit reach compensation until the clip has lifted it.
                        // A small allowance absorbs contact-fit residuals.
                        Delta=Delta.GetClampedToMaxSize(Latch.AuthoredDisplacementCm+2.0);
                    }
                    Object.AddToTranslation(Delta);
                    if(ObjectHasBoxSurface[PartIndex] && ProjectionAlpha>KINDA_SMALL_NUMBER)
                    {
                        const FVector Separation=HeldBoxBodySeparation(Mesh,PartIndex,Object)*ProjectionAlpha;
                        Object.AddToTranslation(Separation);
                        Delta+=Separation;
                    }
                    if(bBodyFollows)Delta=Object.GetLocation()-PreviousObject;
                    Part.AddToTranslation(Delta);
                    Part.SetRotation(Object.GetRotation());
                    ObjectParts[PartIndex]->SetRelativeTransform(Part);
                }
                for(int32 Iteration=0;Iteration<(bRefineTorso?10:3)&&Alpha>KINDA_SMALL_NUMBER;++Iteration)
                {
                    if(bRefineTorso&&Iteration>0)
                    {
                        FVector Reach=FVector::ZeroVector;double Weight=0.0;
                        if(Grip.LeftHandContactAlpha>=.99){Reach+=Grip.LeftHandContactErrorActor;Weight+=1.0;}
                        if(Grip.RightHandContactAlpha>=.99){Reach+=Grip.RightHandContactErrorActor;Weight+=1.0;}
                        if(Weight>0.0&&!ApplyTaskObjectTorsoReach(Mesh,Reach*(.5/Weight)))break;
                    }
                    FVector ContactError,Desired,Offset;
                    const FVector LeftTarget=Object.TransformPosition(Grip.LeftHandState.ObjectAnchorLocal)+TaskObjectOffset;
                    const FVector RightTarget=Object.TransformPosition(Grip.RightHandState.ObjectAnchorLocal)+TaskObjectOffset;
                    if(!ApplyTaskObjectHandIK(Mesh,Object,ObjectLocalCenters[PartIndex],
                        ObjectLocalHalfExtents[PartIndex],true,
                        Grip.LeftHandContactErrorCm,Grip.LeftHandContactAlpha,ContactError,Desired,Offset,
                        &LeftTarget,nullptr,Alpha,false))break;
                    if(bRefineTorso)Grip.LeftHandContactErrorActor=ContactError;
                    if(!ApplyTaskObjectHandIK(Mesh,Object,ObjectLocalCenters[PartIndex],
                        ObjectLocalHalfExtents[PartIndex],false,
                        Grip.RightHandContactErrorCm,Grip.RightHandContactAlpha,ContactError,Desired,Offset,
                        &RightTarget,nullptr,Alpha,false))break;
                    if(bRefineTorso)Grip.RightHandContactErrorActor=ContactError;
                    if(FMath::Max(Grip.LeftHandContactErrorCm,Grip.RightHandContactErrorCm)<0.01)break;
                }
            }
        }
        FinalizeInteractionGraspPose(Mesh);
        if(bGroundedObjectInteraction || bHandDrivenObject)
        {
            if(bGroundedObjectInteraction)ClampReplayHinges(Mesh);
            ResolveBoxHandPenetration(Mesh);
            if(!bGroundedObjectInteraction)ClampReplayHinges(Mesh);
            if (bRouteTransport && bApplyCorrection && Grounding.bEnableFootLock)
                Grounding.RefreshCarryReadback(Mesh,Result);
            UpdateCameraMounts(CurrentSampleA,CurrentSampleB,CurrentBlendAlpha);
        }
    }
    else
    {
        Result->SetBoolField(TEXT("correction_supported"),false);
        Result->SetStringField(TEXT("error"),TEXT("Articulated foot correction requires one visible replay track"));
    }
    FString Out; FJsonSerializer::Serialize(Result,TJsonWriterFactory<>::Create(&Out)); return Out;
}

void AG1ReplayActor::SetReplayFootLockEnabled(bool bEnabled)
{
    if (SourceFootGrounding.bEnableFootLock != bEnabled)
        SourceFootGrounding = FReplayFootGrounding();
    SourceFootGrounding.bEnableFootLock = bEnabled;
}

void AG1ReplayActor::SetReplayPickupFootPlantEnabled(bool bEnabled)
{
    if (bPickupFootPlantEnabled != bEnabled)
        for (auto& Support : PickupSupport) Support = FPickupSupport();
    bPickupFootPlantEnabled = bEnabled;
}

void AG1ReplayActor::SetReplayContinuousFootRecoveryEnabled(bool bEnabled)
{
    // Kept for existing replay callers. SMPL release continuity is now always
    // handled by the single grounding solver, rather than an optional path.
    (void)bEnabled;
}

void AG1ReplayActor::ResetReplayFootLockState()
{
    // A cross-fade between non-adjacent source frames has no meaningful raw
    // foot velocity.  Preserve each embodiment's opt-in setting, but discard
    // anchors, landing timers, derivative history and solver warm starts so
    // the first contiguous pose after the blend establishes a fresh contact.
    TargetMixamoStair=FReplayMixamoStair();
    const bool bSourceEnabled = SourceFootGrounding.bEnableFootLock;
    const bool bTargetEnabled = TargetFootGrounding.bEnableFootLock;
    SourceFootGrounding = FReplayFootGrounding();
    TargetFootGrounding = FReplayRobotFootGrounding();
    SourceFootGrounding.bEnableFootLock = bSourceEnabled;
    const bool bTargetArticulatedEnabled = TargetArticulatedFootGrounding.bEnableFootLock;
    TargetArticulatedFootGrounding = FReplayFootGrounding();
    TargetArticulatedFootGrounding.bEnableFootLock = bTargetArticulatedEnabled;
    TargetFootGrounding.bEnableFootLock = bTargetEnabled;
    for(int32 Track=0;Track<2;++Track)
    {
        GroundedDisplayedLocalPose[Track].Reset();
        for(auto* Hand : {&GripTracks[Track].LeftHandState,&GripTracks[Track].RightHandState})
        {
            Hand->DisplayedPalmInObject.Reset();
            Hand->DisplayedWristInObject.Reset();
        }
    }
}

FString AG1ReplayActor::UpdateReplayRobotFootGrounding(bool bApplyCorrection, float DeltaSeconds, float LeftContact, float RightContact, float LeftSoleClearanceCm, float RightSoleClearanceCm)
{
    TSharedRef<FJsonObject> Result=MakeShared<FJsonObject>();
    if (TargetSkeletalMesh->IsVisible() && !SourceSkeletalMesh->IsVisible())
        Result=TargetFootGrounding.Evaluate(TargetSkeletalMesh,bApplyCorrection,DeltaSeconds,LeftContact,RightContact,LeftSoleClearanceCm,RightSoleClearanceCm,false,bPreserveTaskAuthoredPose||bReplayRobotPreserveAuthoredArms);
    else Result->SetStringField(TEXT("error"),TEXT("G1 adapter requires target-only playback"));
    FString Out; FJsonSerializer::Serialize(Result,TJsonWriterFactory<>::Create(&Out));return Out;
}

void AG1ReplayActor::SetReplayRobotFootLockEnabled(bool bEnabled)
{
    if(TargetFootGrounding.bEnableFootLock!=bEnabled)
    {
        for(auto& Plant:TargetFootGrounding.Plants) Plant.Reset();
        TargetFootGrounding.LockBody=FReplayRobotBodyIK();
    }
    TargetFootGrounding.bEnableFootLock=bEnabled;
}

void AG1ReplayActor::SetReplayRobotPreserveAuthoredArms(bool bEnabled)
{
    if(bReplayRobotPreserveAuthoredArms==bEnabled)return;
    bReplayRobotPreserveAuthoredArms=bEnabled;
    // A changed task constraint invalidates coupled solver/contact history.
    // Keep the requested lock switch, but never reuse a previous policy's pose.
    const bool bLockEnabled=TargetFootGrounding.bEnableFootLock;
    TargetFootGrounding=FReplayRobotFootGrounding();
    TargetFootGrounding.bEnableFootLock=bLockEnabled;
}

FString AG1ReplayActor::UpdateReplayRobotFootGroundingFromMotion(bool bApplyCorrection, float DeltaSeconds)
{
    return EvaluateRobotFootGroundingFromMotion(bApplyCorrection,DeltaSeconds,INDEX_NONE,0.f);
}

FString AG1ReplayActor::UpdateReplayRobotTransportGrounding(float DeltaSeconds,int32 SupportFoot,float SwingClearanceCm)
{
    return EvaluateRobotFootGroundingFromMotion(true,DeltaSeconds,SupportFoot,SwingClearanceCm);
}

FString AG1ReplayActor::UpdateReplayTransportGrounding(float DeltaSeconds, int32 SupportFoot,
    float SwingClearanceCm, bool bSettleSwing)
{
    if (SourceSkeletalMesh->IsVisible() && !TargetSkeletalMesh->IsVisible())
        return ApplyArticulatedGrounding(true,true,DeltaSeconds,SupportFoot,bSettleSwing);
    return EvaluateRobotFootGroundingFromMotion(true,DeltaSeconds,SupportFoot,SwingClearanceCm,bSettleSwing);
}

FString AG1ReplayActor::UpdateReplayTransportStep(float DeltaSeconds, int32 SupportFoot,
    float SwingClearanceCm, bool bSettleSwing, bool bArticulated, FVector SwingOffsetCm, FVector PelvisBiasCm,
    bool bPreserveAuthoredSwing)
{
    const FReplayCarryStep SwingStep{FVector(SwingOffsetCm.X,SwingOffsetCm.Y,0.),
        FMath::Max(0.f,SwingClearanceCm), FVector(PelvisBiasCm.X,PelvisBiasCm.Y,0.), bPreserveAuthoredSwing};
    const bool bSource=SourceSkeletalMesh->IsVisible()&&!TargetSkeletalMesh->IsVisible();
    if (bSource || bArticulated)
        return ApplyArticulatedGrounding(bSource,true,DeltaSeconds,SupportFoot,bSettleSwing,&SwingStep);
    return EvaluateRobotFootGroundingFromMotion(true,DeltaSeconds,SupportFoot,SwingClearanceCm,bSettleSwing,&SwingStep);
}

FString AG1ReplayActor::GetReplayTransportSoleProfile()
{
    const bool bSource = SourceSkeletalMesh->IsVisible();
    const bool bTarget = TargetSkeletalMesh->IsVisible();
    if (bSource == bTarget) return TEXT("{\"valid\":false}");
    UPoseableMeshComponent* Mesh = bSource ? SourceSkeletalMesh : TargetSkeletalMesh;
    const auto* Asset = Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    if (!Asset) return TEXT("{\"valid\":false}");
    TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
    Result->SetStringField(TEXT("pose_prefix"), bSource ? TEXT("source") : TEXT("target"));
    const auto& Skeleton = Asset->GetRefSkeleton();
    TArray<FTransform> Bind;
    for (int32 Index = 0; Index < Skeleton.GetNum(); ++Index)
    {
        const int32 Parent = Skeleton.GetParentIndex(Index);
        const auto& Local = Skeleton.GetRefBonePose()[Index];
        Bind.Add(Parent == INDEX_NONE ? Local : Local * Bind[Parent]);
    }
    TArray<TSharedPtr<FJsonValue>> Feet;
    for (const bool bLeft : {true, false})
    {
        const FName Ankle = ReplayLandmark(Mesh, HumanoidRig::SidedRole(bLeft, TEXT("ankle")));
        const int32 AnkleIndex = Skeleton.FindBoneIndex(Ankle);
        if (AnkleIndex == INDEX_NONE) return TEXT("{\"valid\":false}");
        const FTransform ComponentToWorld = Mesh->GetComponentTransform();
        const FTransform AnkleWorld = Bind[AnkleIndex] * ComponentToWorld;
        TArray<TSharedPtr<FJsonValue>> Points;
        for (const auto& Sample : NavigationFootLock::BuildSoleSamples(*Asset, Ankle))
        {
            FVector Position = FVector::ZeroVector;
            for (const auto& Influence : Sample.Weights)
            {
                const int32 BoneIndex = Skeleton.FindBoneIndex(Influence.Bone);
                if (BoneIndex == INDEX_NONE) return TEXT("{\"valid\":false}");
                Position += Bind[BoneIndex].TransformPosition(Influence.Local) * Influence.Weight;
            }
            // This profile is in world centimetres expressed along the
            // ankle's rotation axes. Removing the imported ankle scale here
            // also shrinks the caller's allowed range for an observed plant.
            const FVector LocalPoint = AnkleWorld.GetRotation().UnrotateVector(
                ComponentToWorld.TransformPosition(Position) - AnkleWorld.GetLocation());
            TArray<TSharedPtr<FJsonValue>> Values;
            for (double Value : {LocalPoint.X, LocalPoint.Y, LocalPoint.Z})
                Values.Add(MakeShared<FJsonValueNumber>(Value));
            Points.Add(MakeShared<FJsonValueArray>(MoveTemp(Values)));
        }
        if (Points.IsEmpty()) return TEXT("{\"valid\":false}");
        auto Foot = MakeShared<FJsonObject>();
        const FQuat Reference = Bind[AnkleIndex].GetRotation();
        TArray<TSharedPtr<FJsonValue>> Rotation;
        for (const double Axis : {Reference.X, Reference.Y, Reference.Z, Reference.W})
            Rotation.Add(MakeShared<FJsonValueNumber>(Axis));
        Foot->SetArrayField(TEXT("reference_xyzw"), MoveTemp(Rotation));
        Foot->SetArrayField(TEXT("sole_points_cm"), MoveTemp(Points));
        Feet.Add(MakeShared<FJsonValueObject>(Foot));
    }
    Result->SetArrayField(TEXT("feet"), Feet);
    Result->SetBoolField(TEXT("valid"), true);
    FString Output;
    FJsonSerializer::Serialize(Result, TJsonWriterFactory<>::Create(&Output));
    return Output;
}

FString AG1ReplayActor::EvaluateRobotFootGroundingFromMotion(bool bApplyCorrection, float DeltaSeconds,
    int32 SupportOverride, float SwingClearanceCm, bool bSettleSwing, const FReplayCarryStep* SwingStep)
{
    TSharedRef<FJsonObject> Result=MakeShared<FJsonObject>();
    if (TargetSkeletalMesh->IsVisible() && !SourceSkeletalMesh->IsVisible())
    {
        const bool bConstrainHinges=bHandDrivenObject||bGroundedObjectInteraction||bContinuousInteractionGrasp;
        for(int32 Side=0;Side<2;++Side)
        {
            const auto& Limit=GripTracks[1].HingeLimits[Side+2];
            TargetFootGrounding.KneeBounds[Side].Reset();
            if(bConstrainHinges&&Limit.Native.IsSet())
                TargetFootGrounding.KneeBounds[Side].Emplace(Limit.Native->Bone,Limit.NativeRangeRadians(FramesPerSecond));
        }
        TargetFootGrounding.Body.bPreserveFreeSwingLegs=bContinuousInteractionGrasp;
        TargetFootGrounding.LockBody.bPreserveFreeSwingLegs=bContinuousInteractionGrasp;
        TargetFootGrounding.Body.bContinueRootCorrection=bContinuousInteractionGrasp&&TargetFootGrounding.bEnableFootLock;
        TargetFootGrounding.LockBody.bContinueRootCorrection=TargetFootGrounding.Body.bContinueRootCorrection;
        TargetFootGrounding.bRefineRollingMaterialContact=bNativeMotionGrounding;
        const double WalkingSample=FMath::Lerp(double(CurrentSampleA),double(CurrentSampleB),double(CurrentBlendAlpha));
        TargetFootGrounding.bRequireWalkingSupport=(bContinuousInteractionGrasp||bNativeMotionGrounding)
            &&GripFullSample>=0.0&&WalkingSample>=GripFullSample&&WalkingSample<=GripReleaseStartSample;
        double HandTransport=0.;
        for(int32 I=0;I<ObjectRoles.Num();++I)if(ObjectRoles[I]==TEXT("target_object")&&TaskObjectLatchStates.IsValidIndex(I))
            HandTransport=GetObjectHandOwnershipAlpha(TaskObjectLatchStates[I],WalkingSample)*TaskObjectLatchStates[I].TemporalGripAlpha;
        for(int32 Side=0;Side<2;++Side)
        {
            auto& Band=TargetFootGrounding.Body.HandReachBands[Side];
            Band.bEnabled=!bReplayRobotPreserveAuthoredArms&&bContinuousInteractionGrasp&&TargetFootGrounding.bEnableFootLock&&GetInteractionHandAlpha(Side==0)>=.99;
            if(Band.bEnabled)
            {
                const FString Prefix=Side?TEXT("right_"):TEXT("left_");
                const FVector Shoulder=TargetSkeletalMesh->GetSocketLocation(FName(*(Prefix+TEXT("shoulder_pitch_link"))));
                const FVector Elbow=TargetSkeletalMesh->GetSocketLocation(FName(*(Prefix+TEXT("elbow_link"))));
                const FVector Wrist=TargetSkeletalMesh->GetSocketLocation(FName(*(Prefix+TEXT("wrist_yaw_link"))));
                const double Upper=FVector::Distance(Shoulder,Elbow),Lower=FVector::Distance(Elbow,Wrist);
                const auto& Hand=Side?GripTracks[1].RightHandState:GripTracks[1].LeftHandState;
                const auto Reach=[&](double Degrees){return FMath::Sqrt(FMath::Max(0.,Upper*Upper+Lower*Lower+2.*Upper*Lower*FMath::Cos(FMath::DegreesToRadians(Degrees))));};
                Band.MinimumCm=Reach(Hand.FrameMaximumBendDegrees);Band.MaximumCm=Reach(Hand.FrameMinimumBendDegrees);
                const FVector GoalActor=Side?GripTracks[1].RightHandDesiredContactActor-GripTracks[1].RightWristToContactActor
                    :GripTracks[1].LeftHandDesiredContactActor-GripTracks[1].LeftWristToContactActor;
                Band.GoalWorld=GetActorTransform().TransformPosition(GoalActor);Band.TransportAlpha=HandTransport;
            }
            TargetFootGrounding.LockBody.HandReachBands[Side]=Band;
        }
        const FVector PelvisBefore=TargetSkeletalMesh->GetSocketTransform(
            TEXT("pelvis"),RTS_Actor).GetLocation();
        const bool bRouteTransport=bHandDrivenObject&&!bContinuousInteractionGrasp
            && (!bGroundedObjectInteraction||SupportOverride!=INDEX_NONE);
        Result=TargetFootGrounding.Evaluate(TargetSkeletalMesh,bApplyCorrection,DeltaSeconds,0.f,0.f,-1.f,-1.f,true,
            bPreserveTaskAuthoredPose||bContinuousInteractionGrasp||bReplayRobotPreserveAuthoredArms,
            SupportOverride,SwingClearanceCm,bRouteTransport,bRouteTransport&&bSettleSwing,bRouteTransport?SwingStep:nullptr,
            bHasCarryAuthoredAnkles[1] ? CarryAuthoredAnkles[1] : nullptr);
        Result->SetBoolField(TEXT("preserve_authored_robot_arms_requested"),bReplayRobotPreserveAuthoredArms);
        const FVector GroundingBodyDelta=TargetSkeletalMesh->GetSocketTransform(
            TEXT("pelvis"),RTS_Actor).GetLocation()-PelvisBefore;
        bool bApplied=false;
        Result->TryGetBoolField(TEXT("applied"),bApplied);
        Result->SetBoolField(TEXT("post_grounding_task_hand_ik_applied"),false);
        if((bApplied||bHandDrivenObject)&&!bPreserveTaskAuthoredPose&&!bReplayRobotPreserveAuthoredArms)
        {
            bool bReappliedAny=false;
            for(int32 I=0;I<ObjectParts.Num();++I)
            {
                if(!ObjectRoles.IsValidIndex(I)||!ObjectRoles[I].Equals(TEXT("target_object"),ESearchCase::IgnoreCase)
                    ||!ObjectLocalCenters.IsValidIndex(I)||!ObjectLocalHalfExtents.IsValidIndex(I)||!IsValid(ObjectParts[I]))continue;
                FTransform PartTransform=ObjectParts[I]->GetRelativeTransform();
                FVector HeldObjectDelta=FVector::ZeroVector;
                if(bHandDrivenObject&&TaskObjectLatchStates.IsValidIndex(I))
                {
                    const FTaskObjectLatchState& Latch=TaskObjectLatchStates[I];
                    const double Sample=FMath::Lerp(static_cast<double>(CurrentSampleA),
                        static_cast<double>(CurrentSampleB),static_cast<double>(CurrentBlendAlpha));
                    AlignCarriedTrunk(TargetSkeletalMesh,I,Sample);
                    HeldObjectDelta=GroundingBodyDelta*GetObjectHandOwnershipAlpha(Latch,Sample)
                        *Latch.TemporalGripAlpha;
                    // Transport a held prop by the body's common translation,
                    // not by residual hand IK. Placement fades this authority
                    // to zero so the final support remains the task endpoint.
                    FTransform GroundedObject(PartTransform.GetRotation(),
                        PartTransform.GetLocation()-TaskObjectOffset);
                    if(FollowCarryingBody(TargetSkeletalMesh,I,Sample,GroundedObject,false))
                        HeldObjectDelta=GroundedObject.GetLocation()
                            -(PartTransform.GetLocation()-TaskObjectOffset);
                    else
                        GroundedObject.AddToTranslation(HeldObjectDelta);
                    PartTransform.AddToTranslation(HeldObjectDelta);
                    // While airborne, reachability is a hard grasp constraint.
                    // Ownership blends the preferred prop trajectory, not the
                    // feasibility correction; attenuating this projection left
                    // both arms chasing an unreachable prop during lift/place.
                    // At the supports, keep task position authoritative and
                    // reconcile the residual through the bounded torso solve.
                    // StopSample is the last moving sample, not the first
                    // supported one: its incoming motion step still needs grip.
                    const bool bAirborne=!bGroundedObjectInteraction&&Sample>=Latch.AuthoredMotionStartSample
                        &&(Sample<=Latch.AuthoredMotionStopSample
                            ||(bContinuousInteractionGrasp&&Latch.TemporalGripAlpha>=0.99));
                    const bool bTerminalHold=bContinuousInteractionGrasp&&!InteractionContactWeights.IsEmpty()
                        &&FMath::Max(InteractionContactWeights.Last().X,InteractionContactWeights.Last().Y)>=0.99;
                    const double ReachWeight=bAirborne?Latch.TemporalGripAlpha
                        *((!bContinuousInteractionGrasp||bTerminalHold)?GetObjectHandOwnershipAlpha(Latch,Sample):1.0)
                        *(1.-CarriedBodyWeight(Latch,Sample)):0.0;
                    FVector ReachDelta=(ProjectHeldObjectToReach(TargetSkeletalMesh,GroundedObject,true)
                        -GroundedObject.GetLocation())*ReachWeight;
                    if(!bContinuousInteractionGrasp)
                        ReachDelta=ReachDelta.GetClampedToMaxSize(Latch.AuthoredDisplacementCm+0.75);
                    if(ObjectHasBoxSurface[I] && ReachWeight>KINDA_SMALL_NUMBER)
                    {
                        FTransform Projected=GroundedObject;
                        Projected.AddToTranslation(ReachDelta);
                        ReachDelta+=HeldBoxBodySeparation(TargetSkeletalMesh,I,Projected)*ReachWeight;
                    }
                    // Grounding/torso clearance changes the shoulder workspace.
                    // Re-evaluate that geometric constraint, never fit the prop
                    // from already-solved hands or move the planted feet.
                    PartTransform.AddToTranslation(ReachDelta);
                    PartTransform.SetRotation(GroundedObject.GetRotation());
                    HeldObjectDelta+=ReachDelta;
                    ObjectParts[I]->SetRelativeTransform(PartTransform);
                }
                const FTransform ObjectTransform(PartTransform.GetRotation(),
                    PartTransform.GetLocation()-TaskObjectOffset);
                FVector LeftError,RightError,LeftDesired,RightDesired,LeftWristToContact,RightWristToContact;
                FVector LeftTarget=GripTracks[1].LeftHandDesiredContactActor+HeldObjectDelta;
                FVector RightTarget=GripTracks[1].RightHandDesiredContactActor+HeldObjectDelta;
                const FVector LeftPalmOffset=GripTracks[1].LeftWristToContactActor;
                const FVector RightPalmOffset=GripTracks[1].RightWristToContactActor;
                const double LeftAlpha=GripTracks[1].LeftHandContactAlpha;
                const double RightAlpha=GripTracks[1].RightHandContactAlpha;
                const bool bLeft=ApplyTaskObjectHandIK(TargetSkeletalMesh,
                    ObjectTransform,ObjectLocalCenters[I],ObjectLocalHalfExtents[I],
                    true,GripTracks[1].LeftHandContactErrorCm,
                    GripTracks[1].LeftHandContactAlpha,LeftError,LeftDesired,
                    LeftWristToContact,&LeftTarget,&LeftPalmOffset,LeftAlpha);
                const bool bRight=ApplyTaskObjectHandIK(TargetSkeletalMesh,
                    ObjectTransform,ObjectLocalCenters[I],ObjectLocalHalfExtents[I],
                    false,GripTracks[1].RightHandContactErrorCm,
                    GripTracks[1].RightHandContactAlpha,RightError,RightDesired,
                    RightWristToContact,&RightTarget,&RightPalmOffset,RightAlpha);
                if(bLeft&&bRight)
                {
                    // Foot grounding can replace the horizontal root-reach
                    // correction chosen during SetReplayBlend. Reconcile the
                    // small remaining normal contact residual through the G1
                    // torso instead; this leaves the grounded feet and their
                    // world-space plant anchors untouched. Elbow bend history
                    // is reused by the override solves, so this cannot re-open
                    // the one-frame elbow snap.
                    for(int32 ReachIteration=0;ReachIteration<16;++ReachIteration)
                    {
                        FVector ReachError=FVector::ZeroVector; int32 ReachCount=0;
                        if(LeftAlpha>0.05&&GripTracks[1].LeftHandContactErrorCm>0.05)
                        { ReachError+=LeftError*LeftAlpha; ++ReachCount; }
                        if(RightAlpha>0.05&&GripTracks[1].RightHandContactErrorCm>0.05)
                        { ReachError+=RightError*RightAlpha; ++ReachCount; }
                        if(ReachCount==0)break;
                        ReachError*=0.5/static_cast<double>(ReachCount);
                        if(!ApplyTaskObjectTorsoReach(TargetSkeletalMesh,ReachError)
                            ||!ApplyTaskObjectHandIK(TargetSkeletalMesh,ObjectTransform,
                                ObjectLocalCenters[I],ObjectLocalHalfExtents[I],
                                true,GripTracks[1].LeftHandContactErrorCm,
                                GripTracks[1].LeftHandContactAlpha,LeftError,LeftDesired,
                                LeftWristToContact,&LeftTarget,&LeftPalmOffset,LeftAlpha)
                            ||!ApplyTaskObjectHandIK(TargetSkeletalMesh,ObjectTransform,
                                ObjectLocalCenters[I],ObjectLocalHalfExtents[I],
                                false,GripTracks[1].RightHandContactErrorCm,
                                GripTracks[1].RightHandContactAlpha,RightError,RightDesired,
                                RightWristToContact,&RightTarget,&RightPalmOffset,RightAlpha))
                        {
                            Result->SetStringField(TEXT("post_grounding_hand_ik_error"),
                                TEXT("Cannot refine grounded G1 torso reach"));
                            break;
                        }
                        LeftTarget=LeftDesired; RightTarget=RightDesired;
                    }
                    GripTracks[1].LeftHandContactErrorActor=LeftError; GripTracks[1].RightHandContactErrorActor=RightError;
                    GripTracks[1].LeftHandDesiredContactActor=LeftDesired; GripTracks[1].RightHandDesiredContactActor=RightDesired;
                    GripTracks[1].LeftWristToContactActor=LeftWristToContact; GripTracks[1].RightWristToContactActor=RightWristToContact;
                    bReappliedAny=true;
                    if(bHandDrivenObject&&!HeldObjectDelta.IsNearlyZero())
                        CacheHandDrivenObjectWorldTransform(I,ObjectTransform,
                            LeftAlpha>0.05||RightAlpha>0.05,false);
                }
                else Result->SetStringField(TEXT("post_grounding_hand_ik_error"),TEXT("Cannot reapply G1 task hand IK"));
            }
            Result->SetBoolField(TEXT("post_grounding_object_refit_applied"),false);
            Result->SetBoolField(TEXT("post_grounding_hand_ik_applied"),bReappliedAny);
            Result->SetNumberField(TEXT("post_grounding_left_hand_contact_error_cm"),GripTracks[1].LeftHandContactErrorCm);
            Result->SetNumberField(TEXT("post_grounding_right_hand_contact_error_cm"),GripTracks[1].RightHandContactErrorCm);
            if(bGroundedObjectInteraction)ResolveBoxHandPenetration(TargetSkeletalMesh);
        }
        if(!bReplayRobotPreserveAuthoredArms)FinalizeInteractionGraspPose(TargetSkeletalMesh);
        if(bHandDrivenObject&&!bGroundedObjectInteraction&&!bReplayRobotPreserveAuthoredArms)
        {
            ResolveBoxHandPenetration(TargetSkeletalMesh);
            ClampReplayHinges(TargetSkeletalMesh);
            Result->SetNumberField(TEXT("post_grounding_left_hand_contact_error_cm"),GripTracks[1].LeftHandContactErrorCm);
            Result->SetNumberField(TEXT("post_grounding_right_hand_contact_error_cm"),GripTracks[1].RightHandContactErrorCm);
        }
        // Grounding can move d435_link even when hand IK is disabled. Refresh
        // sensor mounts independently from any task pose correction.
        if(bApplied)UpdateCameraMounts(CurrentSampleA,CurrentSampleB,CurrentBlendAlpha);
    }
    else Result->SetStringField(TEXT("error"),TEXT("G1 adapter requires target-only playback"));
    FString Out;FJsonSerializer::Serialize(Result,TJsonWriterFactory<>::Create(&Out));return Out;
}

bool AG1ReplayActor::ConfigureReplayMixamoStairs(const FString& StairAnimationPath)
{
    auto* Sequence=LoadObject<UAnimSequence>(nullptr,*StairAnimationPath);
    if(!Sequence||Sequence->GetPlayLength()<=0.f)return false;
    // Reject missing/constant curves rather than silently treating every frame as swing.
    for(FName Curve:{FName(TEXT("footplant_l")),FName(TEXT("footplant_r"))})
    {
        bool HasContact=false,HasSwing=false;
        for(int32 I=0;I<64;++I)
        {
            const bool Contact=Sequence->EvaluateCurveData(Curve,FAnimExtractContext(Sequence->GetPlayLength()*I/64.f),false)>=.5f;
            HasContact|=Contact;HasSwing|=!Contact;
        }
        if(!HasContact||!HasSwing)return false;
    }
    MixamoStairSource=Sequence;TargetMixamoStair=FReplayMixamoStair();return true;
}
bool AG1ReplayActor::SetReplayMixamoStairGaitIntent(const FString& GaitJson)
{
    TargetMixamoStair.bUseSourceGait=false;
    TSharedPtr<FJsonObject> J;
    if(!MixamoStairSource||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(GaitJson),J)||!J.IsValid())return false;
    bool Enabled=false;if(!J->TryGetBoolField(TEXT("enabled"),Enabled))return false;
    if(!Enabled)return true;
    const TArray<TSharedPtr<FJsonValue>>* Values=nullptr;
    if(!J->TryGetArrayField(TEXT("feet"),Values)||Values->Num()!=2)return false;
    FReplayMixamoStair::FSourceGait Parsed[2];
    for(int32 I=0;I<2;++I)
    {
        const auto F=(*Values)[I]->AsObject();if(!F.IsValid())return false;
        bool Contact=false;double Phase=0,Remaining=0;
        const TArray<TSharedPtr<FJsonValue>>* Probe=nullptr;
        if(!F->TryGetBoolField(TEXT("contact"),Contact)||!F->TryGetNumberField(TEXT("phase"),Phase)||
            !F->TryGetNumberField(TEXT("remaining"),Remaining)||!F->TryGetArrayField(TEXT("probe"),Probe)||Probe->Num()!=3||
            !FMath::IsFinite(Phase)||!FMath::IsFinite(Remaining)||Phase<0||Phase>1||Remaining<0)return false;
        Parsed[I].Contact=Contact;Parsed[I].Swing=Phase;Parsed[I].Remaining=Remaining;
        Parsed[I].LandingProbe=FVector((*Probe)[0]->AsNumber(),(*Probe)[1]->AsNumber(),(*Probe)[2]->AsNumber());
        if(Parsed[I].LandingProbe.ContainsNaN())return false;
    }
    for(int32 I=0;I<2;++I)TargetMixamoStair.SourceGait[I]=Parsed[I];
    TargetMixamoStair.bUseSourceGait=true;return true;
}
FString AG1ReplayActor::UpdateReplayMixamoLocomotion(bool bStairMode,float SourceAnimationTime,
    FVector NavigationVelocity,bool bApplyCorrection,float DeltaSeconds)
{
    if(!MixamoStairSource||!bReplayRobotPreserveAuthoredArms||bContinuousInteractionGrasp
        ||!TargetSkeletalMesh->IsVisible()||SourceSkeletalMesh->IsVisible())
        return TEXT("{\"error\":\"Mixamo stairs require explicit source configuration and free target-only G1 locomotion\"}");
    if(!bStairMode&&!TargetMixamoStair.IsActive())
    {
        const FString Flat=UpdateReplayRobotFootGroundingFromMotion(bApplyCorrection,DeltaSeconds);
        if(bApplyCorrection)TargetMixamoStair.ObserveFlat(TargetSkeletalMesh);
        return Flat;
    }
    auto J=TargetMixamoStair.Evaluate(TargetSkeletalMesh,MixamoStairSource,bStairMode,SourceAnimationTime,
        NavigationVelocity,DeltaSeconds,bApplyCorrection,TargetFootGrounding);
    if(bApplyCorrection)UpdateCameraMounts(CurrentSampleA,CurrentSampleB,CurrentBlendAlpha);
    FString Out;FJsonSerializer::Serialize(J,TJsonWriterFactory<>::Create(&Out));return Out;
}

bool AG1ReplayActor::ConfigureReplayMixamoDropContact(const FString& DropProfilePath)
{
    auto* P=LoadObject<UEgoDropProfile>(nullptr,*DropProfilePath);
    if(!P||!P->Action.IsValid()||!P->Action.Animation||P->Action.Animation->GetFName()!=TEXT("jump_down_rail_InPlace"))return false;
    MixamoDropProfile=P;TargetMixamoDropContact=FReplayMixamoDropContact();return true;
}
FString AG1ReplayActor::UpdateReplayMixamoDropContact(bool bDropActive,float SourceAnimationTime,
    FVector SupportHint,FVector ApproachDirection,bool bApplyCorrection,float DeltaSeconds)
{
    if(!MixamoDropProfile||!bReplayRobotPreserveAuthoredArms||bContinuousInteractionGrasp
        ||!TargetSkeletalMesh->IsVisible()||SourceSkeletalMesh->IsVisible())
        return TEXT("{\"error\":\"Mixamo drop contact requires explicit configuration and free target-only G1 playback\"}");
    auto J=TargetMixamoDropContact.Evaluate(TargetSkeletalMesh,MixamoDropProfile,bDropActive,
        SourceAnimationTime,SupportHint,ApproachDirection,bApplyCorrection,DeltaSeconds);
    if(bApplyCorrection)UpdateCameraMounts(CurrentSampleA,CurrentSampleB,CurrentBlendAlpha);
    FString Out;FJsonSerializer::Serialize(J,TJsonWriterFactory<>::Create(&Out));return Out;
}

FString AG1ReplayActor::GetReplayRobotStepProfile()
{
    auto J=TargetStepSolver.Profile(TargetSkeletalMesh);FString Out;FJsonSerializer::Serialize(J,TJsonWriterFactory<>::Create(&Out));return Out;
}
FString AG1ReplayActor::SolveReplayRobotStepTargets(const FString& TargetsJson,bool bApply,float DeltaSeconds)
{
    auto J=MakeShared<FJsonObject>();J->SetBoolField(TEXT("accepted"),false);
    TSharedPtr<FJsonObject> Input;FTransform Goals[2];bool Valid=FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(TargetsJson),Input)&&Input.IsValid();
    const TArray<TSharedPtr<FJsonValue>>* Feet=nullptr;
    Valid=Valid&&Input->TryGetArrayField(TEXT("feet"),Feet)&&Feet->Num()==2;
    if(Valid)for(int32 I=0;I<2;++I)
    {
        const TArray<TSharedPtr<FJsonValue>>* Values=nullptr;
        if(!(*Feet)[I]->TryGetArray(Values)||Values->Num()!=7){Valid=false;break;}
        double V[7]={};for(int32 K=0;K<7;++K){if(!(*Values)[K]->TryGetNumber(V[K])||!FMath::IsFinite(V[K]))Valid=false;}
        if(!Valid)break;FQuat Q(V[3],V[4],V[5],V[6]);if(Q.SizeSquared()<.5){Valid=false;break;}Q.Normalize();Goals[I]=FTransform(Q,FVector(V[0],V[1],V[2]));
    }
    if(Valid&&TargetSkeletalMesh->IsVisible()&&!SourceSkeletalMesh->IsVisible())J=TargetStepSolver.Solve(TargetSkeletalMesh,Goals,bApply,DeltaSeconds);
    else J->SetStringField(TEXT("error"),TEXT("Expected two finite G1 ankle poses"));
    bool bStepApplied=false;
    J->TryGetBoolField(TEXT("applied"),bStepApplied);
    if(bStepApplied&&CurrentSampleA>=0.f&&CurrentSampleB>=0.f)
        UpdateCameraMounts(CurrentSampleA,CurrentSampleB,CurrentBlendAlpha);
    FString Out;FJsonSerializer::Serialize(J,TJsonWriterFactory<>::Create(&Out));return Out;
}

void AG1ReplayActor::PrimeReplayRobotPlantedFeet(float LeftRawGap,float RightRawGap,int32 SupportMask)
{
    if(!TargetSkeletalMesh->IsVisible()||SourceSkeletalMesh->IsVisible())return;
    TargetFootGrounding.Body=TargetFootGrounding.LockBody=TargetStepSolver.Solver;
    TargetFootGrounding.Body.bStepTrajectory=TargetFootGrounding.LockBody.bStepTrajectory=false;
    TargetFootGrounding.bUsingG1Motion=true;TargetFootGrounding.bEnableFootLock=true;
    TargetFootGrounding.bContactInitialized=true;
    for(int32 I=0;I<2;++I)
    {
        const FName Ankle=TargetSkeletalMesh->GetBoneName(TargetStepSolver.Solver.Chains[I].Joints.Last().Bone);
        if(SupportMask&(1<<I))TargetFootGrounding.Plants[I].AdoptSupport(TargetSkeletalMesh->GetSocketTransform(Ankle,RTS_World),I?RightRawGap:LeftRawGap);
        if(!(SupportMask&(1<<I)))TargetFootGrounding.Plants[I].Reset();
        TargetFootGrounding.Landings[I]=FReplayRobotFootGrounding::FLanding();
        TargetFootGrounding.ContactWeights[I]=(SupportMask&(1<<I))?1.f:0.f;TargetFootGrounding.ContactVelocities[I]=0.f;
    }
}

void AG1ReplayActor::BeginReplayRobotStepPreview()
{
    TargetStepSolver.PreviewStack.Add(TargetStepSolver.Solver);
    TargetGroundingPreviewStack.Add(TargetFootGrounding);
    FStepPreviewPose& Pose=TargetPosePreviewStack.AddDefaulted_GetRef();
    Pose.ActorTransform=GetActorTransform();
    Pose.TargetRelativeTransform=TargetSkeletalMesh->GetRelativeTransform();
    Pose.TargetBones=TargetSkeletalMesh->BoneSpaceTransforms;
    Pose.SampleA=CurrentSampleA;Pose.SampleB=CurrentSampleB;Pose.BlendAlpha=CurrentBlendAlpha;
}
void AG1ReplayActor::EndReplayRobotStepPreview()
{
    if(!TargetStepSolver.PreviewStack.IsEmpty()){TargetStepSolver.Solver=TargetStepSolver.PreviewStack.Last();TargetStepSolver.PreviewStack.RemoveAt(TargetStepSolver.PreviewStack.Num()-1);}
    if(!TargetGroundingPreviewStack.IsEmpty()){TargetFootGrounding=TargetGroundingPreviewStack.Last();TargetGroundingPreviewStack.Pop();}
    if(!TargetPosePreviewStack.IsEmpty())
    {
        const FStepPreviewPose Pose=MoveTemp(TargetPosePreviewStack.Last());
        TargetPosePreviewStack.Pop();
        SetActorTransform(Pose.ActorTransform,false,nullptr,ETeleportType::TeleportPhysics);
        // Restore replay objects/camera mounts as well as the raw sample. This
        // does not run foot IK. Reinstall the saved solved pose afterwards, so
        // a rejected preview cannot become the next support anchor.
        if(Pose.SampleA>=0.f&&Pose.SampleB>=0.f)
            SetReplayBlend(Pose.SampleA,Pose.SampleB,Pose.BlendAlpha);
        TargetSkeletalMesh->SetRelativeTransform(Pose.TargetRelativeTransform);
        TargetSkeletalMesh->BoneSpaceTransforms=Pose.TargetBones;
        TargetSkeletalMesh->MarkRefreshTransformDirty();
        TargetSkeletalMesh->RefreshBoneTransforms();
    }
}
