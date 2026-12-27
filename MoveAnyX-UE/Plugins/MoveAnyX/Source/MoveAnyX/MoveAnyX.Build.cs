// Copyright Epic Games, Inc. All Rights Reserved.

using System.IO;
using UnrealBuildTool;

public class MoveAnyX : ModuleRules
{
	public MoveAnyX(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

        PublicIncludePaths.AddRange(new string[]
        {
            Path.Combine(ModuleDirectory, "Public"),
            Path.Combine(ModuleDirectory, "Public", "Grounding"),
            Path.Combine(ModuleDirectory, "Public", "Locomotion"),
            Path.Combine(ModuleDirectory, "Public", "Replay"),
            Path.Combine(ModuleDirectory, "Public", "Traversal"),
            Path.Combine(ModuleDirectory, "Public", "World"),
        });

        PrivateIncludePaths.AddRange(new string[]
        {
            Path.Combine(ModuleDirectory, "Private"),
            Path.Combine(ModuleDirectory, "Private", "Grounding"),
            Path.Combine(ModuleDirectory, "Private", "Interaction"),
            Path.Combine(ModuleDirectory, "Private", "Locomotion"),
            Path.Combine(ModuleDirectory, "Private", "Replay"),
            Path.Combine(ModuleDirectory, "Private", "Tests"),
            Path.Combine(ModuleDirectory, "Private", "Traversal"),
            Path.Combine(ModuleDirectory, "Private", "World"),
        });

        // Preserve file-local solver helpers when the adaptive working set changes.
        bUseUnity = false;

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core",
			"CoreUObject",
			"Engine",
			"InputCore",
			"NavigationSystem",
			"AIModule",
			"SimCapture",
			"AnimGraphRuntime",
			"AnimationCore",
			"ControlRig",
			"PoseSearch",
			"BlendStack",
            "ProceduralMeshComponent",
            "Json",
            "JsonUtilities",
		});

		PrivateDependencyModuleNames.Add("IKRig");
    }
}
