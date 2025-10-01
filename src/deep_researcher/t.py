from langchain_mcp_adapters.client import MultiServerMCPClient

_client = MultiServerMCPClient(
    {
        "math": {
            "command": "python",
            # Make sure to update to the full absolute path to your math_server.py file
            "args": ["D:\Project\Langgraph\my_deep_research_agent\src\deep_researcher\math.py"],
            "transport": "stdio",
        },
         "filesystem": {
        "command": "npx",
        "args": [
            "-y",  # Auto-install if needed
            "@modelcontextprotocol/server-filesystem",
           "D:/Project/Langgraph/my_deep_research_agent/src/deep_researcher/files/",
            
        ],
        "transport": "stdio"  # Communication via stdin/stdout
    }
    }
)

# print("__client.connections: ", _client.connections)

async def test_read_file():
    # Get all available tools
    mcp_tools = await _client.get_tools()
    print(f"\nFound {len(mcp_tools)} MCP tools available")
    
    # First, let's check what directories are allowed
    list_allowed_tool = None
    for tool in mcp_tools:
        if tool.name == 'list_allowed_directories':
            list_allowed_tool = tool
            break
    
    if list_allowed_tool:
        print(f"\n--- Checking allowed directories ---")
        try:
            allowed_result = await list_allowed_tool.ainvoke({})
            print(f"Allowed directories: {allowed_result}")
        except Exception as e:
            print(f"Error getting allowed directories: {e}")
    
    # First, let's list the directory to see what files are available
    list_dir_tool = None
    for tool in mcp_tools:
        if tool.name == 'list_directory':
            list_dir_tool = tool
            break
    
    if list_dir_tool:
        print(f"\n--- Listing directory contents ---")
        try:
            # Try to list the root directory that the filesystem server can access
            dir_result = await list_dir_tool.ainvoke({"path": "."})
            print(f"Directory contents: {dir_result}")
        except Exception as e:
            print(f"Error listing directory: {e}")
            # Let's also try listing with an empty path
            try:
                dir_result = await list_dir_tool.ainvoke({"path": ""})
                print(f"Directory contents (empty path): {dir_result}")
            except Exception as e2:
                print(f"Error listing directory with empty path: {e2}")
    
    # Find the read_file tool
    read_file_tool = None
    for tool in mcp_tools:
        if tool.name == 'read_file':
            read_file_tool = tool
            break
    
    if read_file_tool:
        print(f"\nFound tool: {read_file_tool.name}")
        print(f"Description: {read_file_tool.description}")
        print(f"Args schema: {read_file_tool.args_schema}")
        
        # Test reading some files from the allowed directory
        # The filesystem server is configured for "./src/deep_researcher/files"
        # So we need to use the correct relative paths
        test_files = [
            "D:/Project/Langgraph/my_deep_research_agent/src/deep_researcher/files/Amigos CHAT BOT.pdf",
            "D:/Project/Langgraph/my_deep_research_agent/src/deep_researcher/files/Amigos SACCO.pdf", 
            "D:/Project/Langgraph/my_deep_research_agent/src/deep_researcher/files/coffee_shops_sf.md"
        ]
        
        for i, filename in enumerate(test_files, 1):
            try:
                print(f"\n--- Test {i}: Reading {filename} ---")
                result = await read_file_tool.ainvoke({"path": filename})
                print(f"Successfully read {filename}")
                print(f"Content preview (first 200 chars): {str(result)[:200]}...")
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    else:
        print("\nread_file tool not found!")
        print("Available tools:")
        for tool in mcp_tools:
            print(f"  - {tool.name}: {tool.description}")

    return mcp_tools

import asyncio
asyncio.run(test_read_file())