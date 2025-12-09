-- Include IceModule and dependencies table.
local Pkg = require("Thirdparty/IcePremake/module")
include "../Thirdparty/Dependencies.lua"

-- Create a new module
ExeModule = Pkg.New("IceDiffusion")

-- Your executable project configuration
project(ExeModule.PackageName)
	kind "ConsoleApp"
	language "C++"
	cppdialect "C++17"
	staticruntime "on"

	targetdir ("%{wks.location}/Build/%{prj.name}")
    objdir ("%{wks.location}/Build/%{prj.name}")

	ExeModule:Dependencies {
		Pkg.PRIVATE,
		Dependencies["Spdlog"], -- ProjectB's dependencies.
	}

	files {
		"main.cpp"
	}

	filter "configurations:Debug"
		symbols "on"

	filter "configurations:Release"
		optimize "on"