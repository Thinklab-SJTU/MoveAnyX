using UnrealBuildTool;
public class EgoLocomotionEditor : ModuleRules
{
    public EgoLocomotionEditor(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new [] { "Core", "CoreUObject", "Engine", "UnrealEd", "AnimationCore",
            "MoveAnyX", "AnimGraphRuntime", "AnimGraph", "BlueprintGraph", "Kismet", "KismetCompiler",
            "PoseSearch", "PoseSearchEditor", "BlendStack", "BlendStackEditor", "Json", "JsonUtilities", "AssetRegistry", "NavigationSystem" });
    }
}
