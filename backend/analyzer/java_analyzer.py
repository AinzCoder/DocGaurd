from pathlib import Path
from bisect import bisect_right
import re

from tree_sitter import Language, Parser
import tree_sitter_java
from timing import timed

from models.code_model import (
    Parameter,
    Method,
    Constructor,
    Class,
    CodeFile,
    relative_source_file
)


JAVA_LANGUAGE = Language(tree_sitter_java.language())
parser = Parser(JAVA_LANGUAGE)


def get_node_text(node, source_code):
    return source_code[
        node.start_byte:node.end_byte
    ].decode("utf-8")


def clean_comment(comment: str):
    """
    Converts Java comments/Javadoc into clean text.
    """

    comment = comment.strip()

    if comment.startswith("/**"):
        comment = comment[3:]

    elif comment.startswith("/*"):
        comment = comment[2:]

    if comment.endswith("*/"):
        comment = comment[:-2]

    lines = comment.splitlines()

    cleaned_lines = []

    for line in lines:
        line = line.strip()

        if line.startswith("*"):
            line = line[1:].strip()

        if line.startswith("@"):
            continue

        if line:
            cleaned_lines.append(line)

    return " ".join(cleaned_lines).strip()


def get_previous_comment(node, source_code):
    """
    Finds the comment immediately before a class or method.
    """

    previous = node.prev_sibling

    if previous is None:
        return None

    if previous.type in {
        "comment",
        "line_comment",
        "block_comment"
    }:
        comment = get_node_text(
            previous,
            source_code
        )

        return clean_comment(comment)

    return None


def get_javadoc_parameters(node, source_code):
    previous = node.prev_sibling
    if previous is None or previous.type not in {"comment", "block_comment"}:
        return {}
    comment = get_node_text(previous, source_code)
    if not comment.startswith("/**"):
        return {}
    lines = re.sub(r"^/\*\*|\*/$", "", comment).splitlines()
    descriptions = {}
    current = None
    for line in lines:
        text = re.sub(r"^\s*\*?\s?", "", line).strip()
        match = re.match(r"@param\s+([A-Za-z_$][\w$]*)\s*(.*)", text)
        if match:
            current = match.group(1)
            descriptions[current] = match.group(2).strip()
        elif text.startswith("@"):
            current = None
        elif current and text:
            descriptions[current] = (descriptions[current] + " " + text).strip()
    return descriptions


def getFieldText(node, fieldName, sourceCode):
    fieldNode = node.child_by_field_name(fieldName)
    if fieldNode is None:
        return None
    return get_node_text(fieldNode, sourceCode)


def getParameterName(parameterNode, sourceCode):
    name = getFieldText(parameterNode, "name", sourceCode)
    if name is not None:
        return name

    for child in parameterNode.children:
        if child.type == "variable_declarator":
            nameNode = child.child_by_field_name("name")
            if nameNode is not None:
                return get_node_text(nameNode, sourceCode)

    return None


def getParameterType(parameterNode, sourceCode):
    typeNode = parameterNode.child_by_field_name("type")
    if typeNode is not None:
        parameterType = get_node_text(typeNode, sourceCode)
    else:
        typeNode = next(
            (
                child
                for child in parameterNode.children
                if child.type not in {
                    "variable_declarator",
                    "modifiers",
                    "annotation"
                }
            ),
            None
        )
        parameterType = (
            get_node_text(typeNode, sourceCode)
            if typeNode is not None
            else None
        )

    if parameterType and parameterNode.type == "spread_parameter":
        parameterType += "..."

    dimensions = parameterNode.child_by_field_name("dimensions")
    if parameterType and dimensions is not None:
        parameterType += get_node_text(dimensions, sourceCode)

    return parameterType


def getParameters(parameterNode, sourceCode):
    if parameterNode is None:
        return []
    return [
        Parameter(
            name=getParameterName(child, sourceCode),
            type=getParameterType(child, sourceCode)
        )
        for child in parameterNode.children
        if child.type in {"formal_parameter", "spread_parameter"}
    ]


def source_line_starts(source_code):
    # Avoid Tree-sitter Point access, which can crash the Windows Python binding.
    return [0] + [
        index + 1 for index, byte in enumerate(source_code) if byte == 10
    ]


def source_line_range(node, line_starts):
    startLine = bisect_right(line_starts, node.start_byte)
    endLine = bisect_right(line_starts, node.end_byte)
    if node.end_byte == line_starts[endLine - 1] and endLine > startLine:
        endLine -= 1
    return startLine, endLine


def getSyntaxError(node):
    if node.type == "ERROR" or node.is_missing:
        return node

    for child in node.children:
        syntaxError = getSyntaxError(child)
        if syntaxError is not None:
            return syntaxError

    return None


def analyzeClassNode(
    classNode, sourceCode, lineStarts, enclosingName=None,
    package=None, sourceFile=None
):
    simpleName = getFieldText(classNode, "name", sourceCode)
    className = (
        f"{enclosingName}.{simpleName}"
        if enclosingName
        else simpleName
    )
    classBody = classNode.child_by_field_name("body")
    methods = []
    constructors = []
    nestedClasses = []

    if classBody is not None:
        for member in classBody.children:
            if member.type == "method_declaration":
                methodName = getFieldText(member, "name", sourceCode)
                returnType = getFieldText(member, "type", sourceCode)
                parameterNode = member.child_by_field_name("parameters")
                parameters = getParameters(parameterNode, sourceCode)

                bodyNode = member.child_by_field_name("body")
                startLine, endLine = source_line_range(member, lineStarts)
                methods.append(
                    Method(
                        name=methodName,
                        return_type=returnType,
                        parameters=parameters,
                        comment=get_previous_comment(member, sourceCode),
                        body=(
                            get_node_text(bodyNode, sourceCode)
                            if bodyNode is not None
                            else None
                        ),
                        start_line=startLine,
                        end_line=endLine,
                        parameter_descriptions=get_javadoc_parameters(member, sourceCode)
                    )
                )
            elif member.type in {
                "constructor_declaration", "compact_constructor_declaration"
            }:
                compact = member.type == "compact_constructor_declaration"
                parameterNode = (
                    classNode.child_by_field_name("parameters")
                    if compact else member.child_by_field_name("parameters")
                )
                bodyNode = member.child_by_field_name("body")
                modifierNode = next(
                    (child for child in member.children if child.type == "modifiers"),
                    None
                )
                startLine, endLine = source_line_range(member, lineStarts)
                constructors.append(Constructor(
                    name=getFieldText(member, "name", sourceCode),
                    declaring_class=className,
                    package=package,
                    source_file=sourceFile,
                    parameters=getParameters(parameterNode, sourceCode),
                    comment=get_previous_comment(member, sourceCode),
                    body=get_node_text(bodyNode, sourceCode) if bodyNode else None,
                    start_line=startLine,
                    end_line=endLine,
                    modifiers=[
                        get_node_text(child, sourceCode)
                        for child in modifierNode.children
                        if child.type not in {"annotation", "marker_annotation"}
                    ] if modifierNode else [],
                    compact=compact,
                    parameter_descriptions=get_javadoc_parameters(member, sourceCode)
                ))
            elif member.type in {
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
                "record_declaration",
                "annotation_type_declaration"
            }:
                nestedClasses.append(
                    analyzeClassNode(
                        member,
                        sourceCode,
                        lineStarts,
                        className,
                        package,
                        sourceFile
                    )
                )

    return [
        Class(
            name=className,
            methods=methods,
            comment=get_previous_comment(classNode, sourceCode),
            constructors=constructors
        ),
        *(
            nestedClass
            for nestedClassTree in nestedClasses
            for nestedClass in nestedClassTree
        )
    ]


@timed("tree_sitter.java_analysis")
def analyze_java_file(
    file_path: str,
    source_code: bytes | None = None
) -> CodeFile:

    path = Path(file_path)

    if source_code is None:
        source_code = path.read_bytes()

    tree = parser.parse(source_code)
    root_node = tree.root_node
    line_starts = source_line_starts(source_code)
    if root_node.has_error:
        syntaxError = getSyntaxError(root_node)
        if syntaxError is None:
            raise ValueError(
                f"Java parsing failed for '{path}'; Tree-sitter reported "
                "a syntax error without an error node."
            )
        error_line = bisect_right(line_starts, syntaxError.start_byte)
        error_column = syntaxError.start_byte - line_starts[error_line - 1] + 1
        raise ValueError(
            f"Java syntax error in '{path}' at line "
            f"{error_line}, column {error_column} "
            f"(Tree-sitter node: {syntaxError.type})."
        )

    classNodeTypes = {
        "class_declaration",
        "interface_declaration",
        "enum_declaration",
        "record_declaration",
        "annotation_type_declaration"
    }
    packageNode = next(
        (node for node in root_node.children if node.type == "package_declaration"),
        None
    )
    packageName = None
    if packageNode:
        nameNode = next(
            (node for node in packageNode.named_children
             if node.type in {"identifier", "scoped_identifier"}),
            None
        )
        if nameNode:
            packageName = get_node_text(nameNode, source_code)
    sourceFile = relative_source_file(str(path))
    classes = [
        classInfo
        for classNode in root_node.children
        if classNode.type in classNodeTypes
        for classInfo in analyzeClassNode(
            classNode, source_code, line_starts,
            package=packageName, sourceFile=sourceFile
        )
    ]

    return CodeFile(
        file_path=str(path),
        language="Java",
        classes=classes,
        package=packageName
    )