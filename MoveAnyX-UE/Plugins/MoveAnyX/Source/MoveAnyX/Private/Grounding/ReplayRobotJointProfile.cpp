#include "ReplayRobotJointProfile.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
namespace {
// From this project's Content/WalkAnywhereWorlds/SourceAssets/UnitreeG1Official/
// g1_29dof_with_hand_rev_1_0.urdf (SHA256 97da67732d067c3147fc5fb7b7bafc8982718f4e7f8c92ff82266a4d9c07200d).
// Map the model's zero-pose axes into the actual UE reference bone frames using
// the (x,-y,z) reflection from the motion coordinate frame to UE. Axial vectors
// transform with det(reflection), unlike positions. Imported bone axes are NOT
// assumed to coincide with URDF link axes.
constexpr int32 G1LegJointCount = 6;
const TCHAR* Suffixes[G1LegJointCount] = {TEXT("hip_pitch_link"), TEXT("hip_roll_link"),
    TEXT("hip_yaw_link"), TEXT("knee_link"), TEXT("ankle_pitch_link"), TEXT("ankle_roll_link")};
const FVector ModelAxes[G1LegJointCount] = {FVector(0,1,0), FVector(1,0,0), FVector(0,0,1),
    FVector(0,1,0), FVector(0,1,0), FVector(1,0,0)};
const double OriginPitch[G1LegJointCount] = {0, -.1749, 0, .1749, 0, 0};
const double Minimum[2][G1LegJointCount] = {{-2.5307,-.5236,-2.7576,-.087267,-.87267,-.2618},
    {-2.5307,-2.9671,-2.7576,-.087267,-.87267,-.2618}};
const double Maximum[2][G1LegJointCount] = {{2.8798,2.9671,2.7576,2.8798,.5236,.2618},
    {2.8798,.5236,2.7576,2.8798,.5236,.2618}};

}
bool FReplayRobotJointProfile::Initialize(UPoseableMeshComponent* Mesh)
{
    USkeletalMesh* Asset=Mesh ? Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()) : nullptr;
    if (!Asset) return false;
    if (CachedMesh.Get()==Asset) return ProfileError.IsEmpty();
    CachedMesh=Asset; ProfileError.Empty();
    const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
    const TArray<FTransform>& Rest=Ref.GetRefBonePose();
    const int32 Pelvis=Mesh->GetBoneIndex(TEXT("pelvis"));
    if (Pelvis==INDEX_NONE) {ProfileError=TEXT("G1 pelvis missing"); return false;}
    // The exporter accumulates reference rotations from pelvis, excluding the
    // FBX armature wrapper. Keep that exact convention here.
    for (int32 Side=0; Side<2; ++Side)
    {
        FQuat ReferenceWorld=Rest[Pelvis].GetRotation(), ModelWorld=FQuat::Identity;
        int32 Parent=Pelvis;
        for (int32 I=0; I<G1LegJointCount; ++I)
        {
            FJoint& Joint=Joints[Side][I];
            const FName Name(*(FString(Side ? TEXT("right_") : TEXT("left_"))+Suffixes[I]));
            Joint.Bone=Mesh->GetBoneIndex(Name);
            if (Joint.Bone==INDEX_NONE || Ref.GetParentIndex(Joint.Bone)!=Parent)
            {ProfileError=TEXT("Mesh does not match the G1 six-joint leg hierarchy"); return false;}
            Joint.Rest=Rest[Joint.Bone].GetRotation();
            ReferenceWorld=(ReferenceWorld*Joint.Rest).GetNormalized();
            ModelWorld=(ModelWorld*FQuat(FVector(0,1,0),OriginPitch[I])).GetNormalized();
            const FVector Axis=ModelWorld.RotateVector(ModelAxes[I]);
            Joint.Axis=ReferenceWorld.UnrotateVector(FVector(-Axis.X,Axis.Y,-Axis.Z)).GetSafeNormal();
            Joint.Min=Minimum[Side][I]; Joint.Max=Maximum[Side][I];
            Parent=Joint.Bone;
        }
    }
    return true;
}
