#include "ReplayRobotFootGrounding.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "Math/RotationMatrix.h"
#include "Dom/JsonObject.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"
namespace {
void AddPoint(TSharedRef<FJsonObject> Json, const TCHAR* Key, const FVector& P)
{
    TArray<TSharedPtr<FJsonValue>> Values;
    for (const double V : {P.X, P.Y, P.Z}) Values.Add(MakeShared<FJsonValueNumber>(V));
    Json->SetArrayField(Key, Values);
}
}


TSharedRef<FJsonObject> FReplayRobotFootGrounding::Evaluate(UPoseableMeshComponent* Mesh,
    bool bApply, float DeltaSeconds, float LeftContact, float RightContact, float LeftSoleClearanceCm, float RightSoleClearanceCm,
    bool bInferFromG1Motion, bool bPreserveAuthoredArms, int32 SupportOverride, float SwingClearanceCm,
    bool bCarryTransport, bool bSettleSwing, const FReplayCarryStep* SwingStep, const FVector* AuthoredCarryAnkles)
{
 const double StartSeconds=FPlatformTime::Seconds();
 auto Result=MakeShared<FJsonObject>();
 Result->SetBoolField(TEXT("applied"),false);
 USkeletalMesh* Asset=Mesh?Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()):nullptr;
 FString GeometryError;
 if (!Soles.Prepare(Mesh, GeometryError)) {Result->SetStringField(TEXT("error"), GeometryError); return Result;}
 auto& LOD = Asset->GetResourceForRendering()->LODRenderData[0];
 using FContact = FReplaySoleGeometry::FContact;
 if (!Body.Initialize(Mesh)) {Result->SetStringField(TEXT("error"),Body.ProfileError);return Result;}
 const TArray<FTransform> OriginalPose=Mesh->BoneSpaceTransforms;
 if(bUsingG1Motion!=bInferFromG1Motion)
 {
  bUsingG1Motion=bInferFromG1Motion;
  bHasRawAnkleHistory[0]=bHasRawAnkleHistory[1]=false;
  for(auto& Plant:Plants) Plant.Reset();
  for(auto& Landing:Landings) Landing=FLanding();
  LockBody=FReplayRobotBodyIK();Body.bHasPrevious=false;
  bContactInitialized=false;ContactWeights[0]=ContactWeights[1]=0;ContactVelocities[0]=ContactVelocities[1]=0;
 }
 if (CachedMesh.Get()!=Asset) {
  Transport=FReplayTransportPivot();
  TransportBody=FReplayRobotBodyIK();
  bHasRawAnkleHistory[0]=bHasRawAnkleHistory[1]=false;
  for(auto& Plant:Plants) Plant.Reset(); for(auto& Landing:Landings) Landing=FLanding(); LockBody=FReplayRobotBodyIK();
  CachedMesh=Asset; ContactWeights[0]=ContactWeights[1]=0; ContactVelocities[0]=ContactVelocities[1]=0; bContactInitialized=false;

 }
 FContact Before[2]={Soles.Measure(Mesh,0),Soles.Measure(Mesh,1)};
 float Inputs[2]={LeftContact,RightContact},Offsets[2]={},Minimum[2]={};
 float SourceClearance[2]={LeftSoleClearanceCm,RightSoleClearanceCm};
 TSharedPtr<FJsonObject> MotionPhase[2];
 float DesiredClearance[2]={},ClearanceInfluence[2]={};
 FQuat TargetRotations[2],Reference[2]; FTransform RawAnkle[2];
 TArray<FVector> SoleSurface[2];
 TArray<FVector> SoleCorners[2]; FVector Floors[2],Normals[2];
 float BeforeTilt[2]={}, TargetTilt[2]={};
 const auto& Rest=Asset->GetRefSkeleton().GetRefBonePose();
 TArray<FMatrix44f> SkinMatrices; Mesh->CacheRefToLocalMatrices(SkinMatrices);
 const float Dt=FMath::Clamp(DeltaSeconds,.001f,.1f);
 bool AllowNewContact[2]={true,true};
 const bool bPlannedSupport=bEnableFootLock && (SupportOverride==0||SupportOverride==1);
 if(!bPlannedSupport && Transport.Foot!=INDEX_NONE)
 {
  Transport=FReplayTransportPivot();
  TransportBody=FReplayRobotBodyIK();
 }
 for(int32 I=0;I<2;++I)
  Body.KneeBounds[I]=LockBody.KneeBounds[I]=TransportBody.KneeBounds[I]=KneeBounds[I];
 double RawContactSpeed[2]={},ContactSpeedLimit[2]={};
 if(bApply)ContactFrame.Update(Before[0].Gap,Before[1].Gap,Dt,
     bEnableFootLock&&Body.bPreserveFreeSwingLegs,bRequireWalkingSupport);
 const float PhaseGaps[2]={ContactFrame.Gap(Before[0].Gap),ContactFrame.Gap(Before[1].Gap)};
 Result->SetNumberField(TEXT("raw_contact_floor_bias_cm"),ContactFrame.FloorBiasCm);
 const bool PreviousMotionSupport[2]={Plants[0].IsSupporting()||Landings[0].bActive,Plants[1].IsSupporting()||Landings[1].bActive};
 for(int32 I=0;I<2;++I)
 {
  Reference[I]=Rest[Mesh->GetBoneIndex(TEXT("pelvis"))].GetRotation();
  for(const auto& J:Body.Chains[I].Joints) Reference[I]=(Reference[I]*J.Rest).GetNormalized();
  RawAnkle[I]=Mesh->GetSocketTransform(Mesh->GetBoneName(Body.Chains[I].Joints.Last().Bone),RTS_World);
  if(bInferFromG1Motion)
  {
   Inputs[I]=0.f;SourceClearance[I]=-1.f;
   if(!Before[I].bValid || !Before[1-I].bValid) continue;
   // Preview the same causal policy before grounding. Do not commit its raw
   // anchor: only the later grounded G1 pose may become a world lock target.
   // A low sole during a fast swing is not a plant. Track the SAME material
   // point between raw frames so a changing lowest vertex cannot fake contact.
   // Scale the permissive capture speed by leg length. This guards acquisition
   // only: an established world lock is never released for spatial drift.
   const FVector Hip=Mesh->GetSocketLocation(Mesh->GetBoneName(Body.Chains[I].Joints[0].Bone));
   const FVector Knee=Mesh->GetSocketLocation(Mesh->GetBoneName(Body.Chains[I].Joints[3].Bone));
   const double LegLength=FVector::Distance(Hip,Knee)+FVector::Distance(Knee,RawAnkle[I].GetLocation());
   ContactSpeedLimit[I]=FMath::Max(20.,1.5*LegLength);
   if(bHasRawAnkleHistory[I])
   {
    const FVector Offset=RawAnkle[I].GetRotation().UnrotateVector(Before[I].Sole-RawAnkle[I].GetLocation());
    const FVector PreviousPoint=PreviousRawAnkle[I].GetLocation()+PreviousRawAnkle[I].GetRotation().RotateVector(Offset);
    RawContactSpeed[I]=FVector::VectorPlaneProject((Before[I].Sole-PreviousPoint)/Dt,Before[I].Normal).Size();
    AllowNewContact[I]=RawContactSpeed[I]<=ContactSpeedLimit[I];
   }
   if(bApply){PreviousRawAnkle[I]=RawAnkle[I];bHasRawAnkleHistory[I]=true;}
   auto Preview=Plants[I];
   const FVector Local=Mesh->GetComponentTransform().InverseTransformPosition(RawAnkle[I].GetLocation());
   const FVector Forward=RawAnkle[I].GetRotation().RotateVector(Reference[I].UnrotateVector(FVector::ForwardVector));
   const float ToeDown=FMath::RadiansToDegrees(FMath::Asin(FMath::Clamp(-Forward.Z,-1.,1.)));
   Preview.UpdatePose(RawAnkle[I],PhaseGaps[I],PhaseGaps[1-I],Dt,PreviousMotionSupport[1-I],&Local,
       RawAnkle[I].GetLocation().Z-Before[I].Sole.Z,ToeDown,true,AllowNewContact[I],0.,
       bPlannedSupport?int32(I==SupportOverride):INDEX_NONE);
   MotionPhase[I]=Preview.Status();
   const bool bConfirming=MotionPhase[I]->GetStringField(TEXT("reason"))==TEXT("confirming_contact");
   const bool bNearQuietFloor=AllowNewContact[I] && PhaseGaps[I]<=3.f &&
       FMath::Abs(MotionPhase[I]->GetNumberField(TEXT("raw_gap_velocity_cm_s")))<=8. &&
       !MotionPhase[I]->GetBoolField(TEXT("releasing")) && !MotionPhase[I]->GetBoolField(TEXT("heel_lift_signal"));
   Inputs[I]=Preview.IsSupporting()?1.f:((bConfirming||bNearQuietFloor)?(bContactInitialized?.5f:1.f):0.f);
   // Infer near-floor clearance continuously, before the lock is captured.
   // A binary swing/contact height switch can pull a hovering sole down in one
   // frame. Use only this G1 foot's measured gap and vertical motion to fade in
   // the correction; no source-human clearance or future sample is consulted.
   // An initially low, stationary foot has no previous visible pose to ease
   // from. Establish its floor contact before the first lock is captured.
   if(Preview.IsSupporting() || (!bContactInitialized&&bNearQuietFloor)) SourceClearance[I]=.1f;
   else if(AllowNewContact[I] && !MotionPhase[I]->GetBoolField(TEXT("releasing")) && !MotionPhase[I]->GetBoolField(TEXT("heel_lift_signal")))
   {
    const float Gap=FMath::Max(.1f,Before[I].Gap);
    const float Near=FMath::Clamp(1.f-FMath::Max(.1f,PhaseGaps[I])/3.f,0.f,1.f);
    const float VerticalApproach=FMath::Clamp(1.f-static_cast<float>(MotionPhase[I]->GetNumberField(TEXT("raw_gap_velocity_cm_s")))/20.f,0.f,1.f);
    // A low foot can bob upward in a retargeted stance while the other is
    // clearly above its own floor. Use that independent G1 cue instead of
    // mistaking every small vertical rebound for takeoff. The existing release
    // and heel-lift branches above still exclude a genuinely departing foot.
    const float Lower=FMath::Clamp((Before[1-I].Gap-Before[I].Gap-.65f)/2.f,0.f,1.f);
    const float LowerConfidence=Lower*Lower*(3.f-2.f*Lower);
    const float NearConfidence=Near*Near*(3.f-2.f*Near);
    const float Approach=FMath::Lerp(VerticalApproach,1.f,LowerConfidence);
    const float ContactConfidence=NearConfidence+(1.f-NearConfidence)*NearConfidence*LowerConfidence;
    SourceClearance[I]=FMath::Lerp(Gap,.1f,ContactConfidence*Approach);
   }
  }
 }
 for(int32 I=0;I<2;++I) {
  const float Target=FMath::Clamp(Inputs[I],0.f,1.f);
  // Full support confirmation controls sole leveling, not first contact.
  // Critically damped orientation weight avoids the old 0 -> .5 -> 1 snap.
  // An already-standing first sample has no previous pose to transition from.
  if(!bContactInitialized) ContactWeights[I]=Target;
  else {
   constexpr float Omega=28.f;
   const float Error=ContactWeights[I]-Target;
   const float Term=(ContactVelocities[I]+Omega*Error)*Dt;
   const float Decay=FMath::Exp(-Omega*Dt);
   ContactWeights[I]=FMath::Clamp(Target+(Error+Term)*Decay,0.f,1.f);
   ContactVelocities[I]=(ContactVelocities[I]-Omega*Term)*Decay;
  }
  const FQuat RawRotation=RawAnkle[I].GetRotation();
  TargetRotations[I]=RawRotation;
  const FVector UpLocal=Reference[I].UnrotateVector(FVector::UpVector);
  const FVector ForwardLocal=Reference[I].UnrotateVector(FVector::ForwardVector);
  if(Before[I].bValid) {
   const FVector Up=RawRotation.RotateVector(UpLocal);
   BeforeTilt[I]=FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FVector::DotProduct(Up,Before[I].Normal),-1.,1.)));
   const FVector Forward=FVector::VectorPlaneProject(RawRotation.RotateVector(ForwardLocal),Before[I].Normal).GetSafeNormal();
   if(!Forward.IsNearlyZero()) {
    // Preserve heading and ankle XY. Align only the sole's two tilt axes.
    const FQuat Flat=(FRotationMatrix::MakeFromXZ(Forward,Before[I].Normal).ToQuat()*Reference[I]).GetNormalized();
    TargetRotations[I]=FQuat::Slerp(RawRotation,Flat,ContactWeights[I]).GetNormalized();
   }
   TargetTilt[I]=FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FVector::DotProduct(TargetRotations[I].RotateVector(UpLocal),Before[I].Normal),-1.,1.)));
   // Rotating a foot changes its lowest point. Recompute the target height from
   // actual skinned geometry at the requested angle, never from ankle height=0.
   const FQuat Delta=(TargetRotations[I]*RawRotation.Inverse()).GetNormalized();
   float Lowest=TNumericLimits<float>::Max();
   TArray<FVector> NativeSurface; NativeSurface.Reserve(Soles.Feet[I].Vertices.Num());
   Floors[I]=Before[I].Floor;Normals[I]=Before[I].Normal;
   for(const int32 V:Soles.Feet[I].Vertices) {
    const FVector P=Mesh->GetComponentTransform().TransformPosition(FVector(USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,V,LOD,LOD.SkinWeightVertexBuffer,SkinMatrices)));
    const FVector Rotated=RawAnkle[I].GetLocation()+Delta.RotateVector(P-RawAnkle[I].GetLocation());
    const float Height=FVector::DotProduct(Rotated-Before[I].Floor,Before[I].Normal)/Before[I].Normal.Z;
    Lowest=FMath::Min(Lowest,Height);
    const FVector Native=Reference[I].RotateVector(RawRotation.UnrotateVector(P-RawAnkle[I].GetLocation()));
    NativeSurface.Add(Native);
    SoleSurface[I].Add(RawRotation.UnrotateVector(P-RawAnkle[I].GetLocation()));
   }
   // Support vertices on the ACTUAL lower sole surface, including the bevel.
   // An AABB bottom corner does not necessarily lie on the shoe: constraining
   // that phantom corner lifts a rolling/tilted foot several centimeters.
   // Sample the lower support hull over slopes up to 55 degrees. Each point
   // used by the solver is a real mesh point; no rectangular proxy is added.
   TSet<int32> SupportIndices;
   TArray<FVector> SupportDirections;
   for(double X:{-1.,-.5,0.,.5,1.}) for(double Y:{-1.,-.5,0.,.5,1.})
       SupportDirections.Add(FVector(X,Y,1.));
   // Also include exact current/requested floor directions and nearby tilts,
   // so bevel contact between the coarser hull samples cannot be missed.
   for(const FQuat& Rotation:{RawRotation,TargetRotations[I]}) {
    const FVector Direction=Reference[I].RotateVector(Rotation.UnrotateVector(Before[I].Normal));
    SupportDirections.Add(Direction);
    for(double Offset:{-.1,.1}) {
     SupportDirections.Add(Direction+FVector(Offset,0,0));
     SupportDirections.Add(Direction+FVector(0,Offset,0));
    }
   }
   for(const FVector& Direction:SupportDirections) {
    double Best=TNumericLimits<double>::Max(); int32 Index=INDEX_NONE;
    for(int32 V=0;V<NativeSurface.Num();++V) {
     const double Projection=FVector::DotProduct(NativeSurface[V],Direction);
     if(Projection<Best) {Best=Projection;Index=V;}
    }
    if(Index!=INDEX_NONE && !SupportIndices.Contains(Index)) {
     SupportIndices.Add(Index);
     SoleCorners[I].Add(Reference[I].UnrotateVector(NativeSurface[Index]));
    }
   }
   Minimum[I]=.1f/Before[I].Normal.Z-Lowest;
   // An external same-frame clearance or a G1-inferred near-floor contact
   // can precede full-pose locking. Higher swing clearance remains authored.
   if(FMath::IsFinite(SourceClearance[I]) && SourceClearance[I]>=0.f) {
    const float SourceGap=FMath::Max(.1f,SourceClearance[I]);
    const float Near=FMath::Clamp(1.f-(SourceGap-.15f)/3.f,0.f,1.f);
    ClearanceInfluence[I]=Near*Near*(3.f-2.f*Near);
    DesiredClearance[I]=FMath::Lerp(FMath::Max(.1f,Before[I].Gap),SourceGap,ClearanceInfluence[I]);
    // Solve height against the ROTATED sole. Leveling pivots at contact,
    // rather than lifting the foot and pulling it down on the next frame.
    Offsets[I]=FMath::Max(Minimum[I],FMath::Clamp(DesiredClearance[I]-Lowest,-6.f,6.f));
   } else {
    Offsets[I]=FMath::Max(Minimum[I],FMath::Clamp(Minimum[I],-6.f,6.f)*ContactWeights[I]);
    DesiredClearance[I]=Lowest+Offsets[I];
   }
  }
 }
 bContactInitialized=true;
 Body.RequiredSupportFoot=LockBody.RequiredSupportFoot=INDEX_NONE;
 if((bRequireWalkingSupport||bPlannedSupport) && bInferFromG1Motion && Before[0].bValid && Before[1].bValid)
 {
  // A retargeted heel-roll signal can classify BOTH feet as swing even though
  // this is a walking phase. Then multiplying height correction by zero lets
  // the character hover. The lower actual sole supplies vertical support;
  // leave heading, XY, foot roll and the higher swing leg authored.
  const int32 Support=bPlannedSupport ? SupportOverride : (Before[0].Gap<=Before[1].Gap?0:1);
  if(bPlannedSupport||Before[Support].Gap<10.f)
  {
   Offsets[Support]=Minimum[Support];
   DesiredClearance[Support]=.1f;
   if(bEnableFootLock)Body.RequiredSupportFoot=LockBody.RequiredSupportFoot=Support;
   Result->SetStringField(TEXT("walking_vertical_support"),Support?TEXT("right"):TEXT("left"));
  }
 }
 const bool bTransportSolve=bPlannedSupport && bApply && Before[0].bValid && Before[1].bValid
     && !SoleSurface[0].IsEmpty() && !SoleSurface[1].IsEmpty();
 if(bTransportSolve)
 {
  // Both feet follow the same material-point trajectory as articulated replay.
  // Solve the native joints about a reachable pelvis while the downstream
  // object-contact pass retains ownership of world-space hand targets.
  const int32 Support=SupportOverride, Pelvis=Mesh->GetBoneIndex(TEXT("pelvis"));
  FTransform Goals[2];
  FVector Hips[2],Knees[2],Ankles[2];
  const bool Handoff=Transport.Foot!=Support;
  const bool bReleasing = Handoff && Transport.Foot != INDEX_NONE;
  for(int32 I=0;I<2;++I)
  {
   Hips[I]=Mesh->GetSocketLocation(Mesh->GetBoneName(Body.Chains[I].Joints[0].Bone));
   Knees[I]=Mesh->GetSocketLocation(Mesh->GetBoneName(Body.Chains[I].Joints[3].Bone));
   Ankles[I]=RawAnkle[I].GetLocation();
  }
  if (bCarryTransport)
   Transport.CheckCarryEntry(Hips, Knees, Ankles, Dt, SwingStep);
  for (int32 I = 0; I < 2; ++I)
   Goals[I]=Transport.Target(I,Support,RawAnkle[I],SoleSurface[I],Soles.Feet[I].LocalUp,
       Floors[I],Normals[I],Mesh->GetOwner()->GetActorQuat(),Dt,bSettleSwing,SwingStep,bCarryTransport,
       bReleasing,AuthoredCarryAnkles);
  const int32 Swing=1-Support;
  const bool bEnteringNavigation=SwingStep && SwingStep->bNavigationContact && !bReleasing;
  const double SwingFloorRoom=bCarryTransport && !bSettleSwing && (!Handoff || bEnteringNavigation)
      ? FReplayTransportPivot::CarrySwingFloorRoom(Goals[Swing],SoleSurface[Swing],Floors[Swing],Normals[Swing]) : 0.;
  FVector Shift=bCarryTransport ? Transport.CarryReachShift(Hips,Knees,Ankles,Goals,Support,Dt,SwingStep,
        nullptr,Normals[Swing],SwingFloorRoom)
      : Transport.ReachShift(Hips,Knees,Ankles,Goals,Support,Dt);
  for(int32 I=0;I<2;++I)
  {
   Landings[I]=FLanding();
   Plants[I].UpdatePose(Goals[I],PhaseGaps[I],PhaseGaps[1-I],Dt,false,nullptr,0.,0.,true,true,0.,int32(I==Support));
   Plants[I].SetTransportTarget(Goals[I]);
  }
  const bool Locked[2]={Support==0,Support==1};
  const FQuat Rotation[2]={Goals[0].GetRotation(),Goals[1].GetRotation()};
  const auto Previous=TransportBody;
  const bool bNavigationSolve=bCarryTransport && SwingStep && SwingStep->bNavigationContact;
  TSharedRef<FJsonObject> Solve=MakeShared<FJsonObject>();
  for(int32 Attempt=0;Attempt<3;++Attempt)
  {
   Mesh->BoneSpaceTransforms=OriginalPose;
   Transport.MovePelvis(Mesh,Pelvis,Shift);
   FVector Planar[2]; float Height[2],FloorLimit[2];
   for(int32 I=0;I<2;++I)
   {
    const FVector Offset=Goals[I].GetLocation()-Ankles[I]-Shift;
    Planar[I]=FVector(Offset.X,Offset.Y,0.); Height[I]=Offset.Z;
    FloorLimit[I]=Minimum[I]-FVector::DotProduct(Shift,Normals[I])/Normals[I].Z;
   }
   TransportBody=Previous;
   TransportBody.bStepTrajectory=true;
   TransportBody.bStepRootTranslationProvided=bCarryTransport;
   TransportBody.bPreserveFreeSwingLegs=true;
   TransportBody.StepSupportFoot=bCarryTransport?Support:INDEX_NONE;
   if(bCarryTransport)
   {
    TransportBody.StepSupportPoint=SoleSurface[Support][Transport.Vertex];
    TransportBody.StepFootPositionWeights[Support]=1.;
    TransportBody.StepFootPositionWeights[1-Support]=SwingStep && !SwingStep->bPreserveAuthoredSwing ? .9 : .3;
    // Give contact height priority during a planned landing. When the
    // requested XY and ankle attitude cannot both be reached within the
    // current joint limits, the approaching sole still needs to descend.
    TransportBody.StepFootVerticalWeights[Support]=3.;
    TransportBody.StepFootVerticalWeights[1-Support]=bSettleSwing ? 4. : 1.;
    TransportBody.StepFootOrientationWeights[Support]=1.;
    TransportBody.StepFootOrientationWeights[1-Support]=.35;
   }
   Solve=TransportBody.Solve(Mesh,Height,FloorLimit,Dt,Planar,Rotation,SoleCorners,Floors,Normals,Locked,false,nullptr,true);
   if(bNavigationSolve && !Solve->GetBoolField(TEXT("applied")))
   {
    // Interpolated clip rotations need not be native single-axis rotations.
    // Retry this sample from the nearest admissible leg seed. Keep the
    // original world goals, joint-rate history and all acceptance checks.
    Result->SetObjectField(TEXT("transport_rejected_seed"),Solve);
    bool bFeasible=true;
    double SeedCorrection=0.;
    for(int32 I=0;I<2;++I)
     for(const auto& Joint:Body.Chains[I].Joints)
     {
      const FVector2D Range=Body.JointRange(I,Joint);
      if(Range.X>Range.Y) {bFeasible=false; break;}
      auto& Local=Mesh->BoneSpaceTransforms[Joint.Bone];
      const FQuat Delta=(Joint.Rest.Inverse()*Local.GetRotation()).GetNormalized();
      const double Angle=FMath::UnwindRadians(2.*FMath::Atan2(
          FVector::DotProduct(FVector(Delta.X,Delta.Y,Delta.Z),Joint.Axis),Delta.W));
      const FQuat Seed=(Joint.Rest*FQuat(Joint.Axis,FMath::Clamp(Angle,Range.X,Range.Y))).GetNormalized();
      SeedCorrection=FMath::Max(SeedCorrection,Local.GetRotation().AngularDistance(Seed));
      Local.SetRotation(Seed);
     }
    if(bFeasible && SeedCorrection>UE_SMALL_NUMBER)
    {
     Result->SetNumberField(TEXT("transport_seed_correction_degrees"),FMath::RadiansToDegrees(SeedCorrection));
     Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
     for(int32 I=0;I<2;++I)
     {
      const auto& Chain=Body.Chains[I];
      const FVector SeedAnkle=Mesh->GetSocketLocation(Mesh->GetBoneName(Chain.Joints.Last().Bone));
      const FVector Offset=Goals[I].GetLocation()-SeedAnkle;
      Planar[I]=FVector(Offset.X,Offset.Y,0.); Height[I]=Offset.Z;
      FloorLimit[I]+=Ankles[I].Z+Shift.Z-SeedAnkle.Z;
     }
     Solve=TransportBody.Solve(Mesh,Height,FloorLimit,Dt,Planar,Rotation,SoleCorners,Floors,Normals,Locked,false,nullptr,true);
    }
   }
   if(!Solve->GetBoolField(TEXT("applied")))
   {
    Mesh->BoneSpaceTransforms=OriginalPose; Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
    TransportBody=Previous; Shift=FVector::ZeroVector;
    break;
   }
   // The robot can have tighter rotational limits than the two-bone shell.
   // Re-solve from the same time sample with the residual as a base shift so
   // the swing leg can keep its world trajectory while the support stays put.
   const auto Planted=Soles.Measure(Mesh,Support);
   TArray<FMatrix44f> Skin; Mesh->CacheRefToLocalMatrices(Skin);
   const int32 Vertex=Soles.Feet[Support].Vertices[Transport.Vertex];
   const FVector Actual=Mesh->GetComponentTransform().TransformPosition(FVector(
       USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,Vertex,LOD,LOD.SkinWeightVertexBuffer,Skin)));
   FVector Residual=FVector::VectorPlaneProject(Transport.Anchor-Actual,Normals[Support])
       +Normals[Support]*(.15-Planted.Gap);
   if(Residual.Size()<.03) break;
   const FVector CorrectedShift=bCarryTransport?Transport.LimitCarryPelvis(Shift+Residual):Shift+Residual;
   if(Attempt==2) Transport.MovePelvis(Mesh,Pelvis,CorrectedShift-Shift);
   Shift=CorrectedShift;
  }
  if(Solve->GetBoolField(TEXT("applied")))
  {
   // An exact stance projection also translates the swing leg. Remove any
   // residual penetration using only that leg's native revolute axes. Each
   // gradient is the height change of the actual lowest skinned vertex.
   const int32 Side=1-Support;
   const auto& Chain=TransportBody.Chains[Side];
   for(int32 Iteration=0;Iteration<8;++Iteration)
   {
    const auto Contact=Soles.Measure(Mesh,Side);
    if(!Contact.bValid||Contact.Gap>=.12)break;
    double Gradient[6]={},Angles[6]={},NormSquared=0.;
    for(int32 J=0;J<Chain.Joints.Num();++J)
    {
     const auto& Joint=Chain.Joints[J];
     const auto Pose=Mesh->GetSocketTransform(Mesh->GetBoneName(Joint.Bone),RTS_World);
     const FQuat Delta=(Joint.Rest.Inverse()*Mesh->BoneSpaceTransforms[Joint.Bone].GetRotation()).GetNormalized();
     const double Angle=FMath::UnwindRadians(2.*FMath::Atan2(FVector::DotProduct(
         FVector(Delta.X,Delta.Y,Delta.Z),Joint.Axis),Delta.W));
     const double Slope=FVector::DotProduct(Contact.Normal,FVector::CrossProduct(
         Pose.GetRotation().RotateVector(Joint.Axis),Contact.Sole-Pose.GetLocation()));
     Angles[J]=Angle;
     const FVector2D Range=TransportBody.JointRange(Side,Joint);
     if((Slope>0.&&Angle<Range.Y-1.e-5)||(Slope<0.&&Angle>Range.X+1.e-5))
     {
      Gradient[J]=Slope;
      NormSquared+=Slope*Slope;
     }
    }
    if(NormSquared<1.e-5)break;
    const double Lift=(.15-Contact.Gap)*Contact.Normal.Z;
    for(int32 J=0;J<Chain.Joints.Num();++J)
    {
     const auto& Joint=Chain.Joints[J];
     const FVector2D Range=TransportBody.JointRange(Side,Joint);
     const double Next=FMath::Clamp(Angles[J]+FMath::Clamp(Lift*Gradient[J]/NormSquared,-.08,.08),Range.X,Range.Y);
     Mesh->BoneSpaceTransforms[Joint.Bone].SetRotation((Joint.Rest*FQuat(Joint.Axis,Next)).GetNormalized());
     TransportBody.Previous[Chain.Variable+J]+=Next-Angles[J];
     TransportBody.PreviousStepAngles[Chain.Variable+J]=Next;
    }
    Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
   }
  }
  if(bNavigationSolve && !Solve->GetBoolField(TEXT("applied")))
  {
   // Rejection restored the raw pose. Its reset is not a measured velocity.
   Transport.PelvisShift=Shift;
   Transport.CarryVelocity=FVector::ZeroVector;
  }
  else if(bCarryTransport)Transport.RememberCarryPelvis(Shift);
  else Transport.PelvisShift=Shift;
  Result->SetObjectField(TEXT("lock_body_ik"),Solve);
  Result->SetBoolField(TEXT("applied"),Solve->GetBoolField(TEXT("applied")));
  Result->SetBoolField(TEXT("transport_handoff"),Handoff);
  AddPoint(Result,TEXT("transport_pelvis_shift_cm"),Shift);
  if(bCarryTransport)Result->SetNumberField(TEXT("transport_reach_demand_cm"),Transport.CarryReachDemand);
  if(bSettleSwing)Result->SetBoolField(TEXT("transport_swing_settling"),true);
 }
 else if(bApply&&Before[0].bValid&&Before[1].bValid) {
  const FReplayRobotBodyIK SavedBody=Body;
  auto Solve=Body.Solve(Mesh,Offsets,Minimum,Dt,nullptr,TargetRotations,SoleCorners,Floors,Normals,nullptr,false,nullptr,bPreserveAuthoredArms);
  // A redundant arm branch may stop at the authored correction budget even
  // though the same wrist target is reachable. Retry only its initial guess;
  // retain temporal priors, root speed bounds and every acceptance threshold.
  if (!Solve->GetBoolField(TEXT("applied")) && Solve->HasField(TEXT("max_hand_position_error_cm")))
  {
   Body=SavedBody;
   auto Retry=Body.Solve(Mesh,Offsets,Minimum,Dt,nullptr,TargetRotations,SoleCorners,Floors,Normals,nullptr,true,nullptr,bPreserveAuthoredArms);
   Retry->SetObjectField(TEXT("initial_attempt"),Solve);
   Retry->SetBoolField(TEXT("authored_arm_seed_retry"),true);
   Solve=Retry;
  }
  Result->SetObjectField(TEXT("body_ik"),Solve);
  Result->SetBoolField(TEXT("applied"),Solve->GetBoolField(TEXT("applied")));
 }
 bool bLockRequested=bTransportSolve;
 if(!bTransportSolve && (bEnableFootLock||bInferFromG1Motion) && bApply && Result->GetBoolField(TEXT("applied")))
 {
  const TArray<FTransform> GroundedPose=Mesh->BoneSpaceTransforms;
  FTransform Targets[2]; bool Locked[2]={};
  const bool HasDisplayed[2]={Plants[0].HasDisplayedPose(),Plants[1].HasDisplayedPose()};
  const FTransform Displayed[2]={Plants[0].DisplayedPose(),Plants[1].DisplayedPose()};
  const bool PreviousSupport[2]={Plants[0].IsSupporting()||Landings[0].bActive,Plants[1].IsSupporting()||Landings[1].bActive};
  for(int32 I=0;I<2;++I)
  {
   const FName Ankle=Mesh->GetBoneName(Body.Chains[I].Joints.Last().Bone);
   FTransform Grounded=Mesh->GetSocketTransform(Ankle,RTS_World);
   const FVector Local=Mesh->GetComponentTransform().InverseTransformPosition(RawAnkle[I].GetLocation());
   const FVector Forward=RawAnkle[I].GetRotation().RotateVector(Reference[I].UnrotateVector(FVector::ForwardVector));
   const float ToeDown=FMath::RadiansToDegrees(FMath::Asin(FMath::Clamp(-Forward.Z,-1.,1.)));
   auto& Landing=Landings[I];
   bool bStartedLanding=false;
   if(bPlannedSupport) Landing=FLanding();
   if(!bPlannedSupport && bInferFromG1Motion && bEnableFootLock && !Plants[I].IsActive() && !Landing.bActive &&
      MotionPhase[I] && MotionPhase[I]->GetBoolField(TEXT("locked")))
   {
    const FVector Up=Grounded.GetRotation().RotateVector(Reference[I].UnrotateVector(FVector::UpVector));
    const float Tilt=FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FVector::DotProduct(Up,Normals[I]),-1.,1.)));
    const auto Contact=Soles.Measure(Mesh,I);
    const FVector Heading=FVector::VectorPlaneProject(Grounded.GetRotation().RotateVector(
        Reference[I].UnrotateVector(FVector::ForwardVector)),Normals[I]).GetSafeNormal();
    if(Contact.bValid && (Tilt>2.f||(Body.bPreserveFreeSwingLegs&&Contact.Gap>.25f)) && !Heading.IsNearlyZero())
    {
     Landing=FLanding(); Landing.bActive=true; bStartedLanding=true;
    Landing.StartGap=PhaseGaps[I];
     Landing.StartRotation=Grounded.GetRotation();
     Landing.FlatRotation=(FRotationMatrix::MakeFromXZ(Heading,Normals[I]).ToQuat()*Reference[I]).GetNormalized();
     Landing.ContactWorld=Contact.Sole;
    Landing.Vertex=Contact.Vertex;
     // Both the sole samples and this pivot offset are in world centimeters,
     // expressed in ankle orientation. InverseTransformPosition would divide
     // by the G1 import scale (100), but RotateVector below does not restore it.
     Landing.ContactOffsetCm=Grounded.GetRotation().UnrotateVector(Contact.Sole-Grounded.GetLocation());
     Landing.Target=Landing.LastSolved=Grounded;
     Landing.Duration=FMath::Clamp(Tilt/90.f,.12f,.22f);
    }
   }
   if(Landing.bActive)
   {
    if(!bStartedLanding) Landing.Seconds+=Dt;
    // Do not keep a toe pinned after an actual takeoff, or wait indefinitely
    // for an infeasible landing. Reuse the existing smooth swing recovery.
    const double Rise=PhaseGaps[I]-Landing.StartGap;
    const bool bDeparting=Rise>1.8 && MotionPhase[I] &&
        MotionPhase[I]->GetNumberField(TEXT("raw_gap_velocity_cm_s"))>4.;
    // The raw-motion phase owns settling eligibility. A pivot cannot
     // remain locked after the foot has returned to swing.
     const bool bContactPhase=MotionPhase[I] &&
         (MotionPhase[I]->GetBoolField(TEXT("locked")) ||
          MotionPhase[I]->GetStringField(TEXT("reason"))==TEXT("confirming_contact"));
     Landing.LostContactSeconds=bContactPhase?0.f:Landing.LostContactSeconds+Dt;
     if(bDeparting || Landing.LostContactSeconds>=.05f || Landing.Seconds>.4f)
    {
     Plants[I].ReleaseUnsettledContact(Landing.LastSolved,Grounded);
     Landing.bActive=false; Landing.bReady=false;
    }
    else if(Landing.bReady)
    {
     // Capture a pose actually solved on the preceding frame, not an
     // unachieved flat target or this frame's moving animation ankle.
     Grounded=Landing.LastSolved;
    }
    else
    {
     const double T=FMath::Clamp(double(Landing.Seconds/Landing.Duration),0.,1.);
     const double W=T*T*T*(T*(T*6.-15.)+10.);
     const FQuat Rotation=FQuat::Slerp(Landing.StartRotation,Landing.FlatRotation,W).GetNormalized();
     FVector Position=Landing.ContactWorld-Rotation.RotateVector(Landing.ContactOffsetCm);
     // The mesh has a bevel: retain the contact's XY pivot, but use the
     // actual lower surface for Z instead of forcing a phantom sole corner.
     double Lowest=TNumericLimits<double>::Max();
     for(const FVector& P:SoleSurface[I]) Lowest=FMath::Min(Lowest,
         FVector::DotProduct(Position+Rotation.RotateVector(P)-Floors[I],Normals[I]));
     if(!SoleSurface[I].IsEmpty()) Position.Z+=(.1-Lowest)/Normals[I].Z;
     Landing.Target=FTransform(Rotation,Position,Grounded.GetScale3D());
     if(bStartedLanding)
     {
      Landing.InitialPlanarShiftCm=FVector::DistXY(Position,Grounded.GetLocation());
      ensureMsgf(Landing.InitialPlanarShiftCm<.01f,TEXT("Landing pivot changed ankle XY before any roll"));
     }
    }
   }
   double PlantHeightCorrectionCm=0.;
   if(bEnableFootLock && !Plants[I].IsSupporting() && !Landing.bActive &&
       (bPlannedSupport ? I==SupportOverride : (!Plants[I].IsActive() && AllowNewContact[I])))
   {
    // Before freezing a new anchor, measure the sole after the coupled body
    // solve. Its ground correction can leave a supporting ankle too high.
    // Correct the capture height without changing the raw contact classifier
    // or moving an established anchor. Rolling landings keep LastSolved.
    const FContact Contact=Soles.Measure(Mesh,I);
    if(Contact.bValid) PlantHeightCorrectionCm=.1-Contact.Gap;
    if(bPlannedSupport && HasDisplayed[I] && !SoleSurface[I].IsEmpty())
    {
     // Capture the foot that was actually rendered. The incoming authored
     // pose may have moved substantially when the outgoing foot was locked.
     Grounded=Displayed[I];
     double Gap=TNumericLimits<double>::Max();
     for(const FVector& Point:SoleSurface[I])
      Gap=FMath::Min(Gap,FVector::DotProduct(Grounded.GetLocation()
          +Grounded.GetRotation().RotateVector(Point)-Floors[I],Normals[I]));
     PlantHeightCorrectionCm=(.1-Gap)/Normals[I].Z;
    }
   }
   Targets[I]=Plants[I].UpdatePose(Grounded,PhaseGaps[I],PhaseGaps[1-I],Dt,PreviousSupport[1-I],&Local,
       RawAnkle[I].GetLocation().Z-Before[I].Sole.Z,ToeDown,!Landing.bActive||Landing.bReady,
       AllowNewContact[I],PlantHeightCorrectionCm,bPlannedSupport?int32(I==SupportOverride):INDEX_NONE);
   if(Landing.bActive && Plants[I].IsSupporting()) Landing.bActive=false;
   if(bPlannedSupport && I==SupportOverride && Before[I].bValid)
   {
    Targets[I]=Transport.Target(I,SupportOverride,RawAnkle[I],SoleSurface[I],Soles.Feet[I].LocalUp,Floors[I],Normals[I],
        Mesh->GetOwner()->GetActorQuat(),Dt);
    Plants[I].SetTransportTarget(Targets[I]);
   }
   Locked[I]=Plants[I].IsSupporting(); bLockRequested|=Plants[I].IsActive();
   if(Landing.bActive)
   {
    Targets[I]=Landing.bReady?Landing.LastSolved:Landing.Target;
    // A moving contact target needs native-body reachability just like a
    // full plant. It remains separately reported as settling, not locked.
    Locked[I]=true; bLockRequested=true;
   }
  }
  // Keep a cancelled landing's inertial recovery above the actual floor.
  // This only changes unlocked swing targets, never a world support anchor.
  double ReleaseFloorLift[2]={};
  double SwingTrackingWeight[2]={};
  for(int32 I=0;I<2;++I) if(!Locked[I] && (Plants[I].IsActive()||bPlannedSupport))
  {
   double Clearance=.1;
   if(bPlannedSupport && HasDisplayed[I] && !SoleSurface[I].IsEmpty())
   {
    FBox Extent(ForceInit);
    double Travel=0.;
    for(const FVector& Point:SoleSurface[I])
    {
     Extent+=Point;
     const FVector BeforePoint=Displayed[I].GetLocation()+Displayed[I].GetRotation().RotateVector(Point);
     const FVector TargetPoint=Targets[I].GetLocation()+Targets[I].GetRotation().RotateVector(Point);
     Travel=FMath::Max(Travel,FVector::Dist(BeforePoint,TargetPoint));
    }
    const double StepLimit=6.*Extent.GetSize().Size()*Dt;
    if(Travel>StepLimit)
    {
     const double Alpha=StepLimit/Travel;
     Targets[I].SetLocation(FMath::Lerp(Displayed[I].GetLocation(),Targets[I].GetLocation(),Alpha));
     Targets[I].SetRotation(FQuat::Slerp(Displayed[I].GetRotation(),Targets[I].GetRotation(),Alpha).GetNormalized());
     SwingTrackingWeight[I]=.65;
    }
    // A low foot can remain on the floor when it has no swing to follow.
    // Raise the clearance only as the target actually moves across the floor.
    const double PlanarStep=FVector::DistXY(Displayed[I].GetLocation(),Targets[I].GetLocation());
    const double Swing=FMath::Clamp((PlanarStep/FMath::Max(StepLimit,.01)-.12)/.88,0.,1.);
    Clearance=FMath::Max(Clearance,double(SwingClearanceCm)*Swing*Swing*(3.-2.*Swing));
   }
   double Gap=TNumericLimits<double>::Max();
   for(const FVector& Point:SoleSurface[I]) Gap=FMath::Min(Gap,
       FVector::DotProduct(Targets[I].GetLocation()+Targets[I].GetRotation().RotateVector(Point)-Floors[I],Normals[I]));
   if(Gap<Clearance)
   {
    ReleaseFloorLift[I]=Clearance-Gap;
    Targets[I].AddToTranslation(Normals[I]*ReleaseFloorLift[I]);
   }
  }
  Result->SetNumberField(TEXT("left_release_floor_lift_cm"),ReleaseFloorLift[0]);
  Result->SetNumberField(TEXT("right_release_floor_lift_cm"),ReleaseFloorLift[1]);
  const int32 WalkingSupport=Body.RequiredSupportFoot;
  if(bEnableFootLock && WalkingSupport!=INDEX_NONE && !Locked[WalkingSupport])
  {
   // The release curve owns XY and roll, but its old airborne height must
   // not undo this frame's independently inferred walking support. Measure
   // the rotated sole in the SAME floor frame used by native body IK.
   double Gap=TNumericLimits<double>::Max();
   for(const FVector& Corner:SoleCorners[WalkingSupport])
    // SoleCorners are already in centimetres, including the component scale.
    // Match BodyIK's End.Location + End.Rotation * Corner exactly.
    Gap=FMath::Min(Gap,FVector::DotProduct(Targets[WalkingSupport].GetLocation()
        +Targets[WalkingSupport].GetRotation().RotateVector(Corner)
        -Floors[WalkingSupport],Normals[WalkingSupport]));
   if(Gap<TNumericLimits<double>::Max())
   {
    Targets[WalkingSupport].AddToTranslation(Normals[WalkingSupport]*(.1-Gap));
    Result->SetBoolField(TEXT("release_preserves_walking_floor"),true);
   }
  }
  if(bEnableFootLock && (bLockRequested || (LockBody.bHasPrevious&&!Body.bPreserveFreeSwingLegs)))
  {
   // Solve from the raw replay pose so the original wrist goals stay exact.
   Mesh->BoneSpaceTransforms=OriginalPose; Mesh->MarkRefreshTransformDirty(); Mesh->RefreshBoneTransforms();
   FVector Planar[2]; float Height[2]; FQuat Rotation[2]; double ReleaseWeights[2];
   for(int32 I=0;I<2;++I)
   {
    const FVector Delta=Targets[I].GetLocation()-RawAnkle[I].GetLocation();
    Planar[I]=FVector(Delta.X,Delta.Y,0);Height[I]=Delta.Z;Rotation[I]=Targets[I].GetRotation();
    ReleaseWeights[I]=FMath::Max(Plants[I].GetReleaseWeight(),SwingTrackingWeight[I]);
   }
   // During lift-off, fade tracking strength with the same release curve.
   // The first release sample still tracks the last support pose strongly;
   // weakening it immediately would bypass the continuous target trajectory.
   // During lift-off, follow the smooth release target as a soft goal.
   // Only actual support retains the high-priority immutable world anchor.
   // This lets a departing leg respect reachability and the floor without
   // discarding the whole body correction when the old anchor falls behind.
   const auto SavedLockBody=LockBody;
   TSharedRef<FJsonObject> LockSolve=MakeShared<FJsonObject>();
   bool bAccepted=false;
   for(int32 Attempt=0;Attempt<(bRefineRollingMaterialContact?4:1);++Attempt)
   {
    // Each refinement is the SAME time sample. Restore solver history so it
    // cannot consume the temporal movement budget more than once per frame.
    Mesh->BoneSpaceTransforms=OriginalPose;Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
    LockBody=SavedLockBody;
    LockSolve=LockBody.Solve(Mesh,Height,Minimum,Dt,Planar,Rotation,SoleCorners,Floors,Normals,Locked,false,ReleaseWeights,bPreserveAuthoredArms);
    bAccepted=LockSolve->GetBoolField(TEXT("applied"));
    if(bAccepted) for(int32 I=0;I<2;++I)
    {
     const auto Contact=Soles.Measure(Mesh,I);
     if(!Contact.bValid || Contact.Gap<-.03f) bAccepted=false;
    }
    if(!bAccepted||!bRefineRollingMaterialContact)break;
    bool bNeedsRefinement=false;
    TArray<FMatrix44f> Skin;Mesh->CacheRefToLocalMatrices(Skin);
    for(int32 I=0;I<2;++I) if(Landings[I].bActive&&Landings[I].Vertex!=INDEX_NONE)
    {
     const FVector Actual=Mesh->GetComponentTransform().TransformPosition(FVector(
        USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,Landings[I].Vertex,LOD,LOD.SkinWeightVertexBuffer,Skin)));
     const FVector Error=Landings[I].ContactWorld-Actual;
     if(FVector(Error.X,Error.Y,0).Size()>.03)
     {
      if(Attempt<3){Planar[I]+=FVector(Error.X,Error.Y,0);bNeedsRefinement=true;}
      else if(FVector(Error.X,Error.Y,0).Size()>.1)bAccepted=false;
     }
    }
    if(!bNeedsRefinement)break;
   }
   if(!bAccepted)
   {
    Mesh->BoneSpaceTransforms=GroundedPose;Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
    // The solver history must describe the pose actually displayed. Keeping
    // an old rejected root offset can poison later, otherwise feasible steps.
    LockBody=Body;
   }
   else if(Body.bPreserveFreeSwingLegs)
   {
    // New-policy grounding must inherit the joint history of the displayed
    // plant pose. Otherwise a failed next landing falls back to an unrelated
    // vertical-only history and jumps even with temporal bounds in each pass.
    Body=LockBody;
   }
   LockSolve->SetBoolField(TEXT("final_pose_applied"),bAccepted);Result->SetObjectField(TEXT("lock_body_ik"),LockSolve);
   for(int32 I=0;I<2;++I) if(Landings[I].bActive && bAccepted)
   {
    auto& Landing=Landings[I];
    Landing.LastSolved=Mesh->GetSocketTransform(Mesh->GetBoneName(Body.Chains[I].Joints.Last().Bone),RTS_World);
    const double PositionError=FVector::Distance(Landing.LastSolved.GetLocation(),Landing.Target.GetLocation());
    const double AngleError=FMath::RadiansToDegrees(Landing.LastSolved.GetRotation().AngularDistance(Landing.FlatRotation));
    Landing.bReady=Landing.Seconds>=Landing.Duration && PositionError<=.1 && AngleError<=.2;
   }
  }
  else if(bEnableFootLock&&Body.bPreserveFreeSwingLegs)LockBody=Body;
 }
 Result->SetBoolField(TEXT("foot_lock_enabled"),bEnableFootLock);
 Result->SetBoolField(TEXT("foot_lock_requested"),bEnableFootLock&&bLockRequested);
 if(bPlannedSupport)Result->SetStringField(TEXT("planned_support"),SupportOverride?TEXT("right"):TEXT("left"));
 TArray<TSharedPtr<FJsonValue>> Feet;
 for(int32 I=0;I<2;++I) {
  auto F=MakeShared<FJsonObject>(); const auto After=Soles.Measure(Mesh,I);
  F->SetStringField(TEXT("side"),I?TEXT("right"):TEXT("left"));
  F->SetBoolField(TEXT("ground_hit"),Before[I].bValid&&After.bValid);
  F->SetNumberField(TEXT("vertex_count"),Soles.Feet[I].Vertices.Num());
  F->SetNumberField(TEXT("input_contact_weight"),Inputs[I]); F->SetNumberField(TEXT("contact_weight"),ContactWeights[I]);
  auto LandingStatus=MakeShared<FJsonObject>();
  const auto& Landing=Landings[I];
  LandingStatus->SetBoolField(TEXT("active"),Landing.bActive);
  LandingStatus->SetBoolField(TEXT("ready_for_full_plant"),Landing.bReady);
  LandingStatus->SetNumberField(TEXT("seconds"),Landing.Seconds);
  LandingStatus->SetNumberField(TEXT("lost_contact_seconds"),Landing.LostContactSeconds);
  F->SetNumberField(TEXT("raw_contact_speed_cm_s"),RawContactSpeed[I]);
  F->SetNumberField(TEXT("capture_speed_limit_cm_s"),ContactSpeedLimit[I]);
  F->SetBoolField(TEXT("new_contact_allowed"),AllowNewContact[I]);
  LandingStatus->SetNumberField(TEXT("duration_seconds"),Landing.Duration);
  LandingStatus->SetNumberField(TEXT("vertex"),Landing.Vertex);
  AddPoint(LandingStatus,TEXT("contact_world"),Landing.ContactWorld);
  AddPoint(LandingStatus,TEXT("contact_offset_cm"),Landing.ContactOffsetCm);
  LandingStatus->SetNumberField(TEXT("initial_target_planar_shift_cm"),Landing.InitialPlanarShiftCm);
  F->SetObjectField(TEXT("landing"),LandingStatus);
  F->SetNumberField(TEXT("before_gap_cm"),Before[I].Gap); F->SetNumberField(TEXT("after_gap_cm"),After.Gap);
  F->SetNumberField(TEXT("phase_gap_cm"),PhaseGaps[I]);
  F->SetNumberField(TEXT("requested_offset_cm"),Offsets[I]);
  F->SetNumberField(TEXT("source_sole_clearance_cm"),SourceClearance[I]);
  if(MotionPhase[I]) F->SetObjectField(TEXT("g1_motion_phase"),MotionPhase[I]);
  F->SetNumberField(TEXT("clearance_influence"),ClearanceInfluence[I]);
  F->SetNumberField(TEXT("desired_clearance_cm"),DesiredClearance[I]);
  const FTransform FinalAnkle=Mesh->GetSocketTransform(Mesh->GetBoneName(Body.Chains[I].Joints.Last().Bone),RTS_World);
  if (bPlannedSupport || (bApply && bCarryTransport && bEnableFootLock))
   Transport.Displayed[I] = FinalAnkle;
  if(bEnableFootLock||bInferFromG1Motion)
  {
   Plants[I].ReportSolve(FinalAnkle);F->SetObjectField(TEXT("plant"),Plants[I].Status());
  }
  const FVector LocalUp=Reference[I].UnrotateVector(FVector::UpVector);
  const float FinalTilt=FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FVector::DotProduct(FinalAnkle.GetRotation().RotateVector(LocalUp),Before[I].Normal),-1.,1.)));
  F->SetNumberField(TEXT("before_sole_tilt_degrees"),BeforeTilt[I]);F->SetNumberField(TEXT("target_sole_tilt_degrees"),TargetTilt[I]);F->SetNumberField(TEXT("after_sole_tilt_degrees"),FinalTilt);
  TArray<FMatrix44f> FinalSkin;Mesh->CacheRefToLocalMatrices(FinalSkin);
  if(bPlannedSupport && I==SupportOverride && Soles.Feet[I].Vertices.IsValidIndex(Transport.Vertex))
  {
   const int32 Vertex=Soles.Feet[I].Vertices[Transport.Vertex];
   const FVector Actual=Mesh->GetComponentTransform().TransformPosition(FVector(
       USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,Vertex,LOD,LOD.SkinWeightVertexBuffer,FinalSkin)));
   const bool bPivot=Transport.bMaterialPivot;
   const double Residual=FVector::DistXY(Actual,Transport.Anchor);
   LandingStatus->SetBoolField(TEXT("active"),bPivot);
   LandingStatus->SetBoolField(TEXT("started_this_update"),Transport.bNewMaterialAnchor);
   if(bTransportSolve)
   {
    const bool bApplied=Result->GetBoolField(TEXT("applied"));
    Result->SetBoolField(TEXT("foot_lock_accepted"),bApplied && Before[I].bValid && After.bValid
        && After.Gap>=-.1 && After.Gap<=1. && Residual<=.1);
   }
   LandingStatus->SetNumberField(TEXT("vertex"),Vertex);
   LandingStatus->SetNumberField(TEXT("actual_contact_error_xy_cm"),Residual);
   LandingStatus->SetNumberField(TEXT("candidate_contact_error_xy_cm"),Residual);
   AddPoint(LandingStatus,TEXT("actual_contact_world"),Actual);
   AddPoint(LandingStatus,TEXT("contact_world"),Transport.Anchor);
   if(bPivot)
   {
    const auto Plant=F->GetObjectField(TEXT("plant"));
    Plant->SetBoolField(TEXT("locked"),false);
    Plant->SetBoolField(TEXT("full_lock_applied"),false);
   }
  }
  if(Landing.Vertex!=INDEX_NONE && !(bPlannedSupport && I==SupportOverride))
  {
   const FVector ActualContact=Mesh->GetComponentTransform().TransformPosition(FVector(
       USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,Landing.Vertex,LOD,LOD.SkinWeightVertexBuffer,FinalSkin)));
   AddPoint(LandingStatus,TEXT("actual_contact_world"),ActualContact);
   LandingStatus->SetNumberField(TEXT("actual_contact_error_xy_cm"),FVector::DistXY(ActualContact,Landing.ContactWorld));
  }
  Soles.ReportSoleEnds(Mesh, I, After, *F);
  AddPoint(F,TEXT("sole_before"),Before[I].Sole);AddPoint(F,TEXT("sole_after"),After.Sole);AddPoint(F,TEXT("floor"),Before[I].Floor);
  Feet.Add(MakeShared<FJsonValueObject>(F));
 }
 Result->SetArrayField(TEXT("feet"),Feet);
 if(bPlannedSupport)
     Transport.bHasDisplayed=true;
 else if(bApply && bCarryTransport && bEnableFootLock)
     Transport.bHasDisplayed=Before[0].bValid&&Before[1].bValid;
 Result->SetNumberField(TEXT("evaluation_ms"),(FPlatformTime::Seconds()-StartSeconds)*1000.);
 Result->SetBoolField(TEXT("correction_supported"),true);
 Result->SetStringField(TEXT("support_source"),bInferFromG1Motion?TEXT("G1_raw_foot_motion_and_world_floor"):TEXT("corrected_SMPL_contact_phase"));
 Result->SetBoolField(TEXT("uses_exported_smpl_corrections"),!bInferFromG1Motion);
 return Result;
}
