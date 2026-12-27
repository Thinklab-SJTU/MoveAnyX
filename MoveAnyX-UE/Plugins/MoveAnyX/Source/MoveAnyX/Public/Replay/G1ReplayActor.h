#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "ReplayFootGrounding.h"
#include "ReplayRobotFootGrounding.h"
#include "ReplayRobotStepTargets.h"
#include "ReplayMixamoStair.h"
#include "ReplayMixamoDropContact.h"
#include "G1ReplayActor.generated.h"

class UAnimSequence;
class UEgoDropProfile;
class UPoseableMeshComponent;
class UProceduralMeshComponent;
class USceneComponent;
class USkeletalMeshComponent;
class USkeletalMesh;
class FJsonObject;

UCLASS()
class MOVEANYX_API AG1ReplayActor : public AActor
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable) FString ReadObjectRelativePose(const FString& RequestJson);
    UFUNCTION(BlueprintCallable) FString ExportObjectRelativeHandGeometry(const FString& RequestJson);
    UFUNCTION(BlueprintCallable) FString ApplyObjectRelativePose(const FString& PacketJson);
    AG1ReplayActor();
    UFUNCTION(BlueprintCallable) bool LoadReplayFile(const FString& Path);
    UFUNCTION(BlueprintCallable) bool SetReplayFrame(int32 Index);
    UFUNCTION(BlueprintCallable) bool SetReplaySample(float Frame);
    UFUNCTION(BlueprintCallable) bool SetReplayBlend(float FrameA, float FrameB, float BlendAlpha);
    /** Planning-only native skeleton sample; bypasses task IK and grounding. */
    UFUNCTION(BlueprintCallable) FString SampleNativeTargetArmGeometry(float Frame);
    UFUNCTION(BlueprintCallable) FString SampleNativeInteractionArmGeometry(float Frame);
    UFUNCTION(BlueprintCallable) bool ConfigureLowerBodyLocomotion(const FString& AnimationPath);
    UFUNCTION(BlueprintCallable) bool ConfigureTargetLowerBodyLocomotion(const FString& AnimationPath);
    UFUNCTION(BlueprintCallable) bool SetLowerBodyLocomotion(float TimeSeconds, float BlendAlpha);
    UFUNCTION(BlueprintPure) float GetLowerBodyLocomotionReferenceSpeedCmS() const { return GaitCalibration[0].ReferenceSpeed; }
    UFUNCTION(BlueprintPure) float GetLowerBodyLocomotionForwardYawDegrees() const { return GaitCalibration[0].ForwardYaw; }
    UFUNCTION(BlueprintPure) float GetTargetLowerBodyLocomotionForwardYawDegrees() const { return GaitCalibration[1].ForwardYaw; }
    UFUNCTION(BlueprintPure) float GetTargetLowerBodyLocomotionReferenceSpeedCmS() const { return GaitCalibration[1].ReferenceSpeed; }
    UFUNCTION(BlueprintPure) float GetLowerBodyLocomotionMinPlayRate() const { return GaitCalibration[0].MinPlayRate; }
    UFUNCTION(BlueprintPure) float GetLowerBodyLocomotionMaxPlayRate() const { return GaitCalibration[0].MaxPlayRate; }
    UFUNCTION(BlueprintPure) float GetTargetLowerBodyLocomotionMinPlayRate() const { return GaitCalibration[1].MinPlayRate; }
    UFUNCTION(BlueprintPure) float GetTargetLowerBodyLocomotionMaxPlayRate() const { return GaitCalibration[1].MaxPlayRate; }
    UFUNCTION(BlueprintCallable) bool SetTaskObjectOffset(const FVector Offset);
    UFUNCTION(BlueprintCallable) bool LevelGroundedTaskBox(const FString& Embodiment);
    /**
     * Compensate authored structural-root translation inside the visible mesh.
     * The actor/capsule remains on the navigation route; this offset is local
     * to the selected embodiment and is reset explicitly by the caller.
     */
    UFUNCTION(BlueprintCallable) bool SetReplayMeshRootOffset(
        const FString& Embodiment, const FVector Offset);
    UFUNCTION(BlueprintCallable) bool SetReplayVisibility(bool bShowSource, bool bShowTarget, bool bShowGround);
    UFUNCTION(BlueprintCallable) bool AttachReplaySensor(
        AActor* InSensorActor, const FString& Embodiment, const FString& View,
        const FVector OffsetLocation, const FRotator OffsetRotation);
    UFUNCTION(BlueprintPure, Category="WalkAnywhere|Replay") UPoseableMeshComponent* GetSMPLXSkeletalMesh() const { return SourceSkeletalMesh; }
    UFUNCTION(BlueprintPure, Category="WalkAnywhere|Replay") UPoseableMeshComponent* GetG1SkeletalMesh() const { return TargetSkeletalMesh; }
    UFUNCTION(BlueprintCallable) FString GetReplayStatus() const;
    /** Apply one temporal correction after the route and grounding passes. */
    UFUNCTION(BlueprintCallable) FString FinishGroundedHandFrame(float DeltaSeconds);
    /** Read-only full skeleton/prop dump for stage-by-stage contact diagnosis. */
    UFUNCTION(BlueprintCallable) FString GetReplaySkeletonDebugJson() const;
    /** Read the visible mesh and one prop in a single SPEAR call. Base64 of native doubles,
     *  one world transform (XYZ cm, XYZW quaternion, XYZ scale) per requested bone,
     *  followed by the prop. An empty result denotes a missing mesh, bone or role. */
    UFUNCTION(BlueprintCallable) FString ReadReplayWorldTransforms(
        UPoseableMeshComponent* DrivenMesh, const TArray<FName>& BoneNames, const FString& ObjectRole) const;
    /** Dedicated debug actor only: sample imported tracks without task/ground IK. */
    UFUNCTION(BlueprintCallable) FString SampleNativeSkeletonDebugJson(float FrameA, float FrameB, float BlendAlpha);
    // SMPL-X only. Call after animation blending AND route placement, once per frame.
    // Opt-in, no asset edits; G1 is left unchanged and reports unsupported.
    UFUNCTION(BlueprintCallable) FString ReadReplayLegPose(const FString& Track, bool bIncludeBindPose);
    UFUNCTION(BlueprintCallable) FString ReadReplaySoleVertex(const FString& Track, int32 Side, int32 Vertex);
    UFUNCTION(BlueprintCallable) FString ApplyReplayLegPose(const FString& PacketJson);
    UFUNCTION(BlueprintCallable) FString ReadReplaySoleContacts(const FString& Track);
    UFUNCTION(BlueprintCallable) FString UpdateReplayFootGrounding(bool bApplyCorrection, float DeltaSeconds);
    UFUNCTION(BlueprintCallable) bool ConfigureReplayArticulatedGrounding(const FString& Track, bool bEnableFootLock);
    UFUNCTION(BlueprintCallable) FString UpdateReplayArticulatedGrounding(const FString& Track, float DeltaSeconds, int32 SupportFoot);
    UFUNCTION(BlueprintCallable) void SetReplayFootLockEnabled(bool bEnabled);
    UFUNCTION(BlueprintCallable) void SetReplayPickupFootPlantEnabled(bool bEnabled);
    UFUNCTION(BlueprintCallable) void SetReplayContinuousFootRecoveryEnabled(bool bEnabled);
    UFUNCTION(BlueprintCallable) void SetReplayRobotFootLockEnabled(bool bEnabled);
    /** G1 free locomotion: keep authored local arm poses instead of world wrist contacts.
     * Opt-in after LoadReplayFile; existing HOI behavior remains the default.
     */
    UFUNCTION(BlueprintCallable) void SetReplayRobotPreserveAuthoredArms(bool bEnabled);
    /** Drop contact/velocity history after an intentional non-contiguous pose blend. */
    UFUNCTION(BlueprintCallable) void ResetReplayFootLockState();
    // Experimental G1-only application layer; does not modify source animations.
    UFUNCTION(BlueprintCallable) FString UpdateReplayRobotFootGrounding(bool bApplyCorrection, float DeltaSeconds, float LeftContact, float RightContact, float LeftSoleClearanceCm = -1.0f, float RightSoleClearanceCm = -1.0f);
    // G1-only contact inference. No source contact labels or corrected-human heights.
    UFUNCTION(BlueprintCallable) FString UpdateReplayRobotFootGroundingFromMotion(bool bApplyCorrection, float DeltaSeconds);
    UFUNCTION(BlueprintCallable) FString UpdateReplayRobotTransportGrounding(float DeltaSeconds,
        int32 SupportFoot, float SwingClearanceCm);
    UFUNCTION(BlueprintCallable) FString GetReplayTransportSoleProfile();
    UFUNCTION(BlueprintCallable) FString UpdateReplayTransportGrounding(float DeltaSeconds,
        int32 SupportFoot, float SwingClearanceCm, bool bSettleSwing=false);
    UFUNCTION(BlueprintCallable) FString UpdateReplayTransportStep(float DeltaSeconds,
        int32 SupportFoot, float SwingClearanceCm, bool bSettleSwing, bool bArticulated,
        FVector SwingOffsetCm, FVector PelvisBiasCm, bool bPreserveAuthoredSwing=false);
    /** Explicit opt-in for free Mixamo locomotion only; no HOI call site uses this. */
    UFUNCTION(BlueprintCallable) bool ConfigureReplayMixamoStairs(const FString& StairAnimationPath);
    /** Optional recorded Mixamo gait intent; no HiPHI caller uses this. */
    UFUNCTION(BlueprintCallable) bool SetReplayMixamoStairGaitIntent(const FString& GaitJson);
    /** Exclusive dispatcher: one stair OR flat correction per displayed frame. */
    UFUNCTION(BlueprintCallable) FString UpdateReplayMixamoLocomotion(bool bStairMode, float SourceAnimationTime,
        FVector NavigationVelocity, bool bApplyCorrection, float DeltaSeconds);
    /** Explicit Mixamo jump_down_rail only. Disabled until configured; no HOI hooks. */
    UFUNCTION(BlueprintCallable) bool ConfigureReplayMixamoDropContact(const FString& DropProfilePath);
    UFUNCTION(BlueprintCallable) FString UpdateReplayMixamoDropContact(bool bDropActive,float SourceAnimationTime,
        FVector SupportHint,FVector ApproachDirection,bool bApplyCorrection,float DeltaSeconds);
    UFUNCTION(BlueprintCallable) FString GetReplayRobotStepProfile();
    UFUNCTION(BlueprintCallable) void BeginReplayRobotStepPreview();
    UFUNCTION(BlueprintCallable) void EndReplayRobotStepPreview();
    UFUNCTION(BlueprintCallable) void PrimeReplayRobotPlantedFeet(float LeftRawGap, float RightRawGap, int32 SupportMask);
    UFUNCTION(BlueprintCallable) FString SolveReplayRobotStepTargets(const FString& TargetsJson, bool bApply, float DeltaSeconds);
private:
    struct FRigidPalmFrame
    {
        TWeakObjectPtr<const USkeletalMesh> Mesh;
        FName Wrist;
        TOptional<FQuat> BasisInWrist;
    };
    mutable FRigidPalmFrame RigidPalmFrames[2][2];
    bool SemanticPalmFrame(UPoseableMeshComponent* Mesh, bool bLeft, FQuat& Rotation) const;
    FString ApplyArticulatedGrounding(bool bSource, bool bApplyCorrection, float DeltaSeconds, int32 PreferredSupport,
        bool bSettleSwing=false, const FReplayCarryStep* SwingStep=nullptr);
    FString EvaluateRobotFootGroundingFromMotion(bool bApplyCorrection, float DeltaSeconds,
        int32 SupportOverride, float SwingClearanceCm, bool bSettleSwing=false,
        const FReplayCarryStep* SwingStep=nullptr);
    // Native route playback opts into continuous leg IK independently of a
    // replacement-object hand policy. Existing replay modes keep their defaults.
    bool bNativeMotionGrounding=false;
    bool bNativeGeometryContact=false;
    struct FHandContactState
    {
        bool bHasFace=false;
        int32 FaceAxis=0;
        double FaceSign=1.0;
        int32 PalmFaceAxis=INDEX_NONE;
        double PalmFaceSign=1.0;
        TOptional<FVector> PalmPatchAnchor;
        TOptional<FVector> DisplayedPalmInObject;
        TOptional<FTransform> DisplayedWristInObject;
        double PalmHeadingDegrees=0.0;
        FVector2D PalmTiltDegrees=FVector2D::ZeroVector;
        bool bHasPole=false;
        FVector PoleDirection=FVector::ZeroVector;
        bool bHasBend=false;
        double BendDegrees=0.0;
        double FrameMinimumBendDegrees=8.0;
        double FrameMaximumBendDegrees=180.0;
        bool bHasObjectAnchor=false;
        FVector ObjectAnchorLocal=FVector::ZeroVector;
        bool bHasWristToContactLocal=false;
        FVector WristToContactLocal=FVector::ZeroVector;
        bool bHasWristRotationInObject=false;
        FQuat WristRotationInObject=FQuat::Identity;
        bool bHasSourceSemanticGrip=false;
        FQuat SourceSemanticGripInObject=FQuat::Identity;
        TMap<int32,FQuat> GraspDescendantRotations;
        bool bHasSurfaceVertex=false;
        int32 SurfaceVertexIndex=INDEX_NONE;
        int32 LostContactFrames=0;
        void Reset()
        {
            bHasFace=false;
            FaceAxis=0;
            FaceSign=1.0;
            PalmFaceAxis=INDEX_NONE;
            PalmFaceSign=1.0;
            PalmPatchAnchor.Reset();
            DisplayedPalmInObject.Reset();
            DisplayedWristInObject.Reset();
            PalmHeadingDegrees=0.0;
            PalmTiltDegrees=FVector2D::ZeroVector;
            bHasPole=false;
            PoleDirection=FVector::ZeroVector;
            bHasBend=false;
            BendDegrees=0.0;
            FrameMinimumBendDegrees=8.0;
            FrameMaximumBendDegrees=180.0;
            bHasObjectAnchor=false;
            ObjectAnchorLocal=FVector::ZeroVector;
            bHasWristToContactLocal=false;
            WristToContactLocal=FVector::ZeroVector;
            bHasWristRotationInObject=false;
            WristRotationInObject=FQuat::Identity;
            bHasSourceSemanticGrip=false;
            SourceSemanticGripInObject=FQuat::Identity;
            GraspDescendantRotations.Reset();
            bHasSurfaceVertex=false;
            SurfaceVertexIndex=INDEX_NONE;
            LostContactFrames=0;
        }
    };
    struct FHandSurfaceVertexCache
    {
        const USkeletalMesh* MeshAsset=nullptr;
        TArray<int32> LeftVertexIndices;
        TArray<int32> RightVertexIndices;
        TSet<int32> LeftVertexSet;
        TSet<int32> RightVertexSet;
        TSet<int32> HandVertexIndices;
        TArray<int32> BodySurfaceSamples;
        TArray<FVector3f> SkinnedPositions;
        TArray<int32> LeftPalmPatchIndices;
        TArray<int32> RightPalmPatchIndices;
        TArray<int32> LeftRigidPalmVertexIndices;
        TArray<int32> RightRigidPalmVertexIndices;
        TSet<int32> LeftThumbVertexIndices;
        TSet<int32> RightThumbVertexIndices;
        TMap<int32,TArray<int32>> DigitVertices[2];
    };
    FString GroundedInteractionType;
    TArray<FTransform> GroundedAuthoredLocalPose[2];
    TArray<FTransform> GroundedDisplayedLocalPose[2];
    struct FTaskObjectLatchState
    {
        bool bInitialized=false;
        bool bWasHandDriven=false;
        bool bHasAuthoredReference=false;
        bool bAuthoredObjectMotionActive=false;
        double AuthoredDisplacementCm=0.0;
        double AuthoredTurnDegrees=0.0;
        double AuthoredMotionStartSample=-1.0;
        double AuthoredMotionStopSample=-1.0;
        double TemporalGripAlpha=0.0;
        double HandOwnershipAlpha=0.0;
        FTransform InitialWorld=FTransform::Identity;
        FTransform LastDrivenWorld=FTransform::Identity;
        FTransform InitialAuthoredRelative=FTransform::Identity;
        FVector CarryNominalWorld=FVector::ZeroVector;
        FVector PreviousCarryCorrectionWorld=FVector::ZeroVector;
        FVector CarryCorrectionWorld=FVector::ZeroVector;
        TOptional<FVector> CarryOffsetFromBody;
        TOptional<FTransform> DisplayedCarryAnchor;
        FVector CarryGuideActor=FVector::ZeroVector;
        FQuat CarryRotationFromBody=FQuat::Identity;
        FQuat CarryGuideRotation=FQuat::Identity;
        FVector PreviousCarryCorrectionStep=FVector::ZeroVector;
        FVector CarryCorrectionStep=FVector::ZeroVector;
        int32 CarryFramesWithBody=0;
        void Reset()
        {
            bInitialized=false;
            bWasHandDriven=false;
            bHasAuthoredReference=false;
            bAuthoredObjectMotionActive=false;
            AuthoredDisplacementCm=0.0;
            AuthoredTurnDegrees=0.0;
            AuthoredMotionStartSample=-1.0;
            AuthoredMotionStopSample=-1.0;
            TemporalGripAlpha=0.0;
            HandOwnershipAlpha=0.0;
            InitialWorld=FTransform::Identity;
            LastDrivenWorld=FTransform::Identity;
            InitialAuthoredRelative=FTransform::Identity;
            CarryNominalWorld=FVector::ZeroVector;
            PreviousCarryCorrectionWorld=FVector::ZeroVector;
            CarryCorrectionWorld=FVector::ZeroVector;
            CarryOffsetFromBody.Reset();
            DisplayedCarryAnchor.Reset();
            CarryGuideActor=FVector::ZeroVector;
            CarryRotationFromBody=CarryGuideRotation=FQuat::Identity;
            PreviousCarryCorrectionStep=CarryCorrectionStep=FVector::ZeroVector;
            CarryFramesWithBody=0;
        }
    };
    UPROPERTY() UPoseableMeshComponent* SourceSkeletalMesh;
    UPROPERTY() UPoseableMeshComponent* TargetSkeletalMesh;
    UPROPERTY() USkeletalMeshComponent* SourceSamplerA;
    UPROPERTY() USkeletalMeshComponent* SourceSamplerB;
    UPROPERTY() USkeletalMeshComponent* TargetSamplerA;
    UPROPERTY() USkeletalMeshComponent* TargetSamplerB;
    UPROPERTY() USkeletalMeshComponent* SourceLocomotionSampler;
    UPROPERTY() USkeletalMeshComponent* TargetLocomotionSampler;
    UPROPERTY() UAnimSequence* SourceAnimation;
    UPROPERTY() UAnimSequence* TargetAnimation;
    UPROPERTY() UAnimSequence* SourceLocomotionAnimation;
    UPROPERTY() UAnimSequence* TargetLocomotionAnimation;
    UPROPERTY() TArray<UProceduralMeshComponent*> ObjectParts;
    UPROPERTY() UProceduralMeshComponent* Ground;
    UPROPERTY() TArray<USceneComponent*> CameraMounts;
    TArray<FString> ObjectRoles;
    TArray<int32> ObjectTransformIndices;
    TArray<FVector> ObjectLocalCenters;
    TArray<FVector> ObjectLocalHalfExtents;
    TArray<bool> ObjectHasBoxSurface;
    TArray<FTaskObjectLatchState> TaskObjectLatchStates;
    TArray<uint8> TargetBytes;
    TArray<uint8> CameraMountBytes;
    TArray<FString> CameraMountNames;
    FString TrackIdentities[2];
    int32 ResolveReplayBodyOrTrack(const FString& BodyOrTrack) const;
    struct FReplayCameraBinding
    {
        int32 Side = INDEX_NONE;
        FString View;
        FName Bone;
        FTransform AnchorAtBind;
        FTransform BoneLocal;
    };
    TArray<FReplayCameraBinding> CameraBindings;
    bool BindReplayCameras();
    int32 Frames=0, ManifestPartCount=0, CurrentFrame=-1;
    float CurrentSampleA=-1.0f, CurrentSampleB=-1.0f, CurrentBlendAlpha=0.0f;
    float FramesPerSecond=30.0f;
    float SourceLocomotionTimeSeconds=0.0f;
    float SourceLocomotionBlendAlpha=0.0f;
    float SourceLocomotionPhaseOffsetSeconds=0.0f;
    float TargetLocomotionPhaseOffsetSeconds=0.0f;
    double SourceLocomotionPhaseMatchCost=0.0;
    double TargetLocomotionPhaseMatchCost=0.0;
    bool bPendingSourceLocomotionPhaseMatch=false;
    bool bPendingTargetLocomotionPhaseMatch=false;
    double GripFullSample=-1.0;
    double GripReleaseStartSample=-1.0;
    double GripReleaseEndSample=-1.0;
    FString Error;
    FReplayFootGrounding SourceFootGrounding;
    FReplayFootGrounding TargetArticulatedFootGrounding;
    FReplayRobotFootGrounding TargetFootGrounding;
    UPROPERTY(Transient) TObjectPtr<UAnimSequence> MixamoStairSource;
    FReplayMixamoStair TargetMixamoStair;
    UPROPERTY(Transient) TObjectPtr<UEgoDropProfile> MixamoDropProfile;
    FReplayMixamoDropContact TargetMixamoDropContact;
    bool bReplayRobotPreserveAuthoredArms=false;
    TArray<FReplayRobotFootGrounding> TargetGroundingPreviewStack;
    struct FStepPreviewPose
    {
        FTransform ActorTransform, TargetRelativeTransform;
        TArray<FTransform> TargetBones;
        float SampleA=-1.f, SampleB=-1.f, BlendAlpha=0.f;
    };
    TArray<FStepPreviewPose> TargetPosePreviewStack;
    FReplayRobotStepTargets TargetStepSolver;
    FVector SourceOffset=FVector::ZeroVector;
    FVector TargetOffset=FVector::ZeroVector;
    FVector SourceBaseRelativeLocation=FVector::ZeroVector;
    FVector TargetBaseRelativeLocation=FVector::ZeroVector;
    FVector SourceCalibrationOffset=FVector::ZeroVector;
    FVector TaskObjectOffset=FVector::ZeroVector;
    FVector SourceNavigationRootOffset=FVector::ZeroVector;
    FVector TargetNavigationRootOffset=FVector::ZeroVector;
    struct FPickupSupport
    {
        FTransform AnchorWorld[2];
        TArray<float> ContactWeights[2];
        bool bAnchored[2]{};
        bool bCaptured=false;
        double LastSample=-1.;
        bool bStationary[2]{};
        double ErrorCm[2]{};
        bool bSampled=false;
        bool bReleased=false;
        bool bActive=false;
        double ReleaseAlpha=0.;
    };
    FPickupSupport PickupSupport[2];
    bool bPickupFootPlantEnabled=true;
    FVector TaskObjectScaleFromSource=FVector::OneVector;
    FVector TargetTaskObjectScaleFromSource=FVector::OneVector;
    bool bReplayInitializationComplete=false;
    bool bHandDrivenObject=false;
    // Opt-in for non-carry action profiles. Legacy carry_grasp_v1 is unchanged.
    bool bContinuousInteractionGrasp=false;
    struct FReplayGaitCalibration
    {
        float ReferenceSpeed = 0.f, ForwardYaw = 0.f;
        float MinPlayRate = 0.1f, MaxPlayRate = 2.f;
        TOptional<double> ExpectedTravelYaw;
        TOptional<double> FacingRelativeTravelYaw;
    };
    FReplayGaitCalibration GaitCalibration[2];
    bool ConfigureGait(int32 Track, const FString& AnimationPath);
    double InteractionSample=0.0;
    bool bInteractionFirstFrame=true;
    TArray<FVector2D> InteractionContactWeights;
    TArray<FTransform> InteractionAuthoredLocalPose[2];
    TArray<FTransform> InteractionAuthoredComponentPose[2];
    TArray<FTransform> InteractionPreviousFinalPose[2];
    TArray<FTransform> InteractionPreviousFinalComponentPose[2];
    FVector CarryAuthoredAnkles[2][2];
    bool bHasCarryAuthoredAnkles[2]={false,false};
    bool bInteractionPreviousObjectValid[2]={false,false};
    FVector InteractionPreviousObjectPosition[2]={FVector::ZeroVector,FVector::ZeroVector};
    void FinalizeInteractionGraspPose(UPoseableMeshComponent* Mesh);
    double GetInteractionHandAlpha(bool bLeft) const;
    // A custom mesh changes object geometry/placement, never the baked pose.
    bool bPreserveTaskAuthoredPose=false;
    bool bObjectRelativePose=false;
    bool bObjectRelativePoseApplied=false;
    TArray<FTransform> ObjectRelativeBaseLocalPose;
    FVector ObjectRelativeBaseLocation=FVector::ZeroVector;
    FString ObjectRelativeBaseRig;
    // Ground push/pull keeps the task/support trajectory authoritative.
    bool bGroundedObjectInteraction=false;
    bool bSourceGripContactStarted=false;
    double SourceGripContactSample=-1.0;
    bool bHasSourceGraspReference=false;
    struct FReplayHingeLimit
    {
        FVector AxisInParent=FVector::ZeroVector;
        double MinimumDegrees=0.0;
        double MaximumDegrees=150.0;
        TOptional<double> PreviousFlexion;
        TOptional<FReplayRobotJointProfile::FJoint> Native;
        double NativeStraightDegrees=0.;
        double NativeFlexionSign=1.;
        FVector2D FrameRange(double FramesPerSecond) const;
        FVector2D NativeRangeRadians(double FramesPerSecond) const;
        double ReadNativeFlexion(const UPoseableMeshComponent* Mesh) const;
    };
    void CalibrateReplayHinges(UPoseableMeshComponent* Mesh,UAnimSequence* Animation,int32 Track);
    void UpdateReplayHingeHistory(UPoseableMeshComponent* Mesh,bool bReset);
    void ClampReplayHinges(UPoseableMeshComponent* Mesh, int32 OnlyHinge = INDEX_NONE);
    struct FReplayGripTrack
    {
        FReplayHingeLimit HingeLimits[4]; // Left/right elbow, then left/right knee.
        double ObjectHandDriveAlpha=0.0;
        double ObjectHandDriveErrorCm=0.0;
        double LeftHandContactErrorCm=0.0;
        double RightHandContactErrorCm=0.0;
        double LeftHandSurfaceDistanceCm=0.0;
        double RightHandSurfaceDistanceCm=0.0;
        double LeftHandContactAlpha=0.0;
        double RightHandContactAlpha=0.0;
        double LeftElbowPoleAlignment=1.0;
        double RightElbowPoleAlignment=1.0;
        FVector LeftHandContactErrorActor=FVector::ZeroVector;
        FVector RightHandContactErrorActor=FVector::ZeroVector;
        FVector LeftHandDesiredContactActor=FVector::ZeroVector;
        FVector RightHandDesiredContactActor=FVector::ZeroVector;
        FVector LeftWristToContactActor=FVector::ZeroVector;
        FVector RightWristToContactActor=FVector::ZeroVector;
        FHandContactState LeftHandState;
        FHandContactState RightHandState;
        FQuat TorsoAuthoredLocalRotation=FQuat::Identity;
        FQuat PreviousTorsoCorrection=FQuat::Identity;
        bool bTorsoAuthoredValid=false;
        bool bNavigationStanceAuthoritative=false;
        double TorsoReachDeviationDegrees=0.0;
        double TorsoObjectClearanceCm=0.0;
        FQuat WristInObject[2]={FQuat::Identity,FQuat::Identity};
        FQuat SemanticInObject[2]={FQuat::Identity,FQuat::Identity};
        FVector ForearmInWrist[2]={FVector::ZeroVector,FVector::ZeroVector};
    };
    FReplayGripTrack GripTracks[2];
    FHandSurfaceVertexCache SourceHandSurfaceCache;
    FHandSurfaceVertexCache TargetHandSurfaceCache;
    bool Fail(const FString& Message);
    void MakeMesh(UProceduralMeshComponent* Mesh, const TArray<FVector>& Vertices, const TArray<int32>& Triangles);
    bool UpdatePoseBlend(UPoseableMeshComponent* Output, USkeletalMeshComponent* SamplerA,
        USkeletalMeshComponent* SamplerB, UAnimSequence* Animation,
        float FrameA, float FrameB, float BlendAlpha);
    TArray<FName> ReplayLegBones[2], ReplayPhaseFeet[2];
    bool ApplyLowerBodyLocomotion(int32 Track);
    float FindBestLowerBodyLocomotionPhase(
        USkeletalMeshComponent* Sampler,UAnimSequence* Animation,
        UPoseableMeshComponent* CurrentMesh,const TArray<FName>& Bones,
        const TArray<FName>& Feet,double& OutCost);
    bool SampleSeamlessLowerBodyLocomotionPose(
        USkeletalMeshComponent* Sampler,UAnimSequence* Animation,
        float TimeSeconds,TArray<FTransform>& OutPose);
    bool ApplyPickupFootPlant(int32 Track, double Sample);
    bool ShouldAdaptTaskHands() const;
    bool ApplyTaskObjectHandIK(UPoseableMeshComponent* Mesh,
        const FTransform& ObjectTransform, const FVector& ObjectLocalCenter,
        const FVector& ObjectLocalHalfExtent, bool bLeft, double& OutContactErrorCm,
        double& OutContactAlpha, FVector& OutContactErrorActor,
        FVector& OutDesiredContactActor,
        FVector& OutWristToContactActor,
        const FVector* DesiredContactOverride=nullptr,
        const FVector* WristToContactOverride=nullptr,
        double ContactAlphaOverride=-1.0,
        bool bAllowTangentialSlide=false,
        bool bCaptureOnly=false,
        FVector* OutObjectAnchorLocal=nullptr,
        double AuthoredGripAcquireDistanceCm=0.0,
          double MaximumElbowBendStepDegreesOverride=0.0,
          const FQuat* WristRotationActorOverride=nullptr);
    bool RefreshHandSurfaceVertices(UPoseableMeshComponent* Mesh, bool bFullSurface=false);
    void ResolveBoxHandPenetration(UPoseableMeshComponent* Mesh);
    FVector HeldBoxBodySeparation(UPoseableMeshComponent* Mesh,int32 ObjectIndex,
        const FTransform& ObjectTransform,double AllowedDepthCm=0.8) const;
    bool ReadGroundedPalmPatch(UPoseableMeshComponent* Mesh,bool bLeft,
        TArray<FVector>& Samples,FVector& Normal,FVector& Forward);
    FVector FitGroundedPalmPatch(UPoseableMeshComponent* Mesh,int32 ObjectIndex,
        const FTransform& Object,double GripAlpha,bool bLeft);
    void ClearGroundedDigits(UPoseableMeshComponent* Mesh,int32 ObjectIndex,
        const FTransform& Object,double GripAlpha,bool bLeft,const FVector& RemainingPalmReach);
    FQuat GetGroundedWristRotation(UPoseableMeshComponent* Mesh,bool bLeft,
        const FQuat& ObjectRotation) const;
    void RestoreGroundedHandPose(UPoseableMeshComponent* Mesh);
    void AppendGroundedPalmContactStatus(const TSharedRef<FJsonObject>& Json) const;
    bool FindHandSurfaceContactPoint(UPoseableMeshComponent* Mesh,
        bool bLeft,const FTransform& ObjectTransform,
        const FVector& ObjectLocalCenter,const FVector& ObjectLocalHalfExtent,
        const FHandContactState* HandState,FVector& OutContactActor,
        int32& OutVertexIndex) const;
    bool GetHandSurfaceVertexActorPosition(UPoseableMeshComponent* Mesh,
        int32 VertexIndex,FVector& OutPositionActor) const;
    FVector ProjectHeldObjectToReach(UPoseableMeshComponent* Mesh,const FTransform& ObjectTransform,
        bool bUseCurrentFrameLimits) const;
    int32 GraspReferenceTrack = 0;
    bool UpdateGraspReference(float FrameA,float FrameB,float BlendAlpha);
    bool RefitHandDrivenObjectFromHands(UPoseableMeshComponent* Mesh,
        FHandContactState& LeftState,FHandContactState& RightState,
        const FVector& ObjectLocalCenter,
        const FVector& ObjectLocalHalfExtent,
        const FVector& LeftWristToContact,const FVector& RightWristToContact,
        double LeftAlpha,double RightAlpha,double& FollowAlpha,
        double& FitErrorCm,double& LeftErrorCm,double& RightErrorCm,
        FVector& LeftErrorActor,FVector& RightErrorActor,
        FTransform& ObjectTransform);
    double GetTemporalGripAlpha(const FTaskObjectLatchState& Latch,
        double Sample,bool bSettleBeforeLift=false) const;
    double GetObjectHandOwnershipAlpha(const FTaskObjectLatchState& Latch,
        double Sample) const;
    double CarriedBodyWeight(const FTaskObjectLatchState& Latch,double Sample) const;
    bool FollowCarryingBody(UPoseableMeshComponent* Mesh,int32 PartIndex,double Sample,
        FTransform& Object,bool bCapture);
    void CacheHandDrivenObjectWorldTransform(int32 ObjectIndex,
        const FTransform& ObjectTransform,bool bContactActive,
        bool bAllowAcquisition);
    void AlignCarriedTrunk(UPoseableMeshComponent* Mesh,int32 PartIndex,double Sample);
    bool ApplyTaskObjectTorsoReach(UPoseableMeshComponent* Mesh,
        const FVector& ReachErrorActor);
    bool ApplyTaskObjectRootReach(UPoseableMeshComponent* Mesh,
        const FVector& ReachErrorActor);
    bool ApplyTaskObjectTorsoClearance(UPoseableMeshComponent* Mesh,
        const FTransform& ObjectTransform,
        const FVector& ObjectLocalCenter,
        const FVector& ObjectLocalHalfExtent);
    void UpdateCameraMounts(float FrameA, float FrameB, float BlendAlpha);
};
